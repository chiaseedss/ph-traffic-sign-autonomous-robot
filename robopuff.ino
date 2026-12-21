#include <SoftwareSerial.h>
#include <stdlib.h>

// ESP32-CAM GPIO 14 (TX) -> Arduino Uno Pin 2 (RX). Pin 3 TX left unconnected.
SoftwareSerial espLink(2, 3);

// L298N Control Pins (remove black jumper caps on ENA and ENB)
// Physically: Ch B (6, 11, 12) = Left side | Ch A (5, 8, 7) = Right side
constexpr int PIN_ENA = 6;  // PWM Left Motors  (Timer0)
constexpr int PIN_IN1 = 12;
constexpr int PIN_IN2 = 11;
constexpr int PIN_IN3 = 7;
constexpr int PIN_IN4 = 8;
constexpr int PIN_ENB = 5;  // PWM Right Motors (Timer0)

// Conservative PWM defaults for 5V->12V step-up cable (~100-130 range)
// Used when no live &p=<0..255> override is sent (e.g., from test_motors.py)
// If using a 9V step-up rail instead, raise roughly to: CRUISE=145, CRAWL=110, TURN=160, REV=140
constexpr int PWM_CRUISE = 115;
constexpr int PWM_CRAWL  = 85;
constexpr int PWM_TURN   = 130;
constexpr int PWM_REV    = 110;

// Optional left/right trim if chassis pulls slightly to one side (subtract 0-15 from faster side)
constexpr int TRIM_LEFT  = 0;
constexpr int TRIM_RIGHT = 0;

// Soft-start & 500 ms watchdog safety parameters
constexpr unsigned long WATCHDOG_MS  = 500;
constexpr unsigned long RAMP_STEP_MS = 15;
constexpr int           RAMP_DELTA   = 12;

char activeCmd           = 'S';
int  targetPwmL          = 0;
int  targetPwmR          = 0;
int  currentPwmL         = 0;
int  currentPwmR         = 0;
unsigned long lastCmdMs  = 0;
unsigned long lastRampMs = 0;

// Bounded buffer for #<cmd>[<0..255>]\n packets (e.g., #F\n or #F95\n)
char cmdBuf[8];
byte cmdLen     = 0;
bool readingCmd = false;

void setDirections(bool lFwd, bool lRev, bool rFwd, bool rRev) {
  digitalWrite(PIN_IN1, lFwd ? HIGH : LOW);
  digitalWrite(PIN_IN2, lRev ? HIGH : LOW);
  digitalWrite(PIN_IN3, rFwd ? HIGH : LOW);
  digitalWrite(PIN_IN4, rRev ? HIGH : LOW);
}

void brakeNow() {
  setDirections(false, false, false, false);
  currentPwmL = targetPwmL = 0;
  currentPwmR = targetPwmR = 0;
  analogWrite(PIN_ENA, 0);
  analogWrite(PIN_ENB, 0);
  activeCmd = 'S';
}

void applyCommand(char cmd, int pwmOverride) {
  lastCmdMs = millis();

  if (cmd == 'S') {
    brakeNow();
    return;
  }

  // Zero PWM briefly on direction changes to prevent current spikes on the step-up cable
  if (cmd != activeCmd && !(activeCmd == 'F' && cmd == 'C') && !(activeCmd == 'C' && cmd == 'F')) {
    analogWrite(PIN_ENA, 0);
    analogWrite(PIN_ENB, 0);
    currentPwmL = 0;
    currentPwmR = 0;
  }

  activeCmd = cmd;
  switch (cmd) {
    case 'F': { // Forward cruise
      int p = (pwmOverride >= 0) ? pwmOverride : PWM_CRUISE;
      setDirections(true, false, true, false);
      targetPwmL = max(0, p - TRIM_LEFT);
      targetPwmR = max(0, p - TRIM_RIGHT);
      break;
    }
    case 'C': { // Pedestrian Crossing slow crawl
      int p = (pwmOverride >= 0) ? pwmOverride : PWM_CRAWL;
      setDirections(true, false, true, false);
      targetPwmL = max(0, p - TRIM_LEFT);
      targetPwmR = max(0, p - TRIM_RIGHT);
      break;
    }
    case 'B': { // Straight reverse
      int p = (pwmOverride >= 0) ? pwmOverride : PWM_REV;
      setDirections(false, true, false, true);
      targetPwmL = max(0, p - TRIM_LEFT);
      targetPwmR = max(0, p - TRIM_RIGHT);
      break;
    }
    case 'K': { // Reverse-right K-turn (left reverse, right stopped -> rear right, nose left)
      int p = (pwmOverride >= 0) ? pwmOverride : PWM_TURN;
      setDirections(false, true, false, false);
      targetPwmL = p;
      targetPwmR = 0;
      break;
    }
    case 'L': { // Pivot Left (left reverse, right forward)
      int p = (pwmOverride >= 0) ? pwmOverride : PWM_TURN;
      setDirections(false, true, true, false);
      targetPwmL = p;
      targetPwmR = p;
      break;
    }
    case 'R': { // Pivot Right (left forward, right reverse)
      int p = (pwmOverride >= 0) ? pwmOverride : PWM_TURN;
      setDirections(true, false, false, true);
      targetPwmL = p;
      targetPwmR = p;
      break;
    }
    default:
      brakeNow();
      break;
  }
}

void updateRamp() {
  unsigned long now = millis();
  if (now - lastRampMs < RAMP_STEP_MS) return;
  lastRampMs = now;

  if (currentPwmL < targetPwmL) currentPwmL = min(currentPwmL + RAMP_DELTA, targetPwmL);
  else if (currentPwmL > targetPwmL) currentPwmL = max(currentPwmL - RAMP_DELTA, targetPwmL);

  if (currentPwmR < targetPwmR) currentPwmR = min(currentPwmR + RAMP_DELTA, targetPwmR);
  else if (currentPwmR > targetPwmR) currentPwmR = max(currentPwmR - RAMP_DELTA, targetPwmR);

  analogWrite(PIN_ENA, currentPwmL);
  analogWrite(PIN_ENB, currentPwmR);
}

void setup() {
  pinMode(PIN_ENA, OUTPUT);
  pinMode(PIN_IN1, OUTPUT);
  pinMode(PIN_IN2, OUTPUT);
  pinMode(PIN_IN3, OUTPUT);
  pinMode(PIN_IN4, OUTPUT);
  pinMode(PIN_ENB, OUTPUT);

  brakeNow();
  espLink.begin(9600);
}

void loop() {
  while (espLink.available()) {
    char ch = espLink.read();
    if (ch == '#') {
      readingCmd = true;
      cmdLen = 0;
    } else if (ch == '\n' || ch == '\r') {
      if (readingCmd && cmdLen >= 1) {
        cmdBuf[cmdLen] = '\0';
        char cmd = cmdBuf[0];
        if (cmd == 'F' || cmd == 'C' || cmd == 'B' || cmd == 'L' || cmd == 'R' || cmd == 'S' || cmd == 'K') {
          if (cmdLen == 1) {
            applyCommand(cmd, -1);
          } else {
            bool allDigits = true;
            for (byte i = 1; i < cmdLen; i++) {
              if (cmdBuf[i] < '0' || cmdBuf[i] > '9') {
                allDigits = false;
                break;
              }
            }
            if (allDigits) {
              long val = constrain(atol(&cmdBuf[1]), 0L, 255L);
              applyCommand(cmd, (int)val);
            }
          }
        }
      }
      readingCmd = false;
      cmdLen = 0;
    } else if (readingCmd) {
      if (cmdLen < sizeof(cmdBuf) - 2) {
        cmdBuf[cmdLen++] = ch;
      } else {
        readingCmd = false;  // Discard corrupted oversized packet
        cmdLen = 0;
      }
    }
  }

  // Halt motors if no heartbeat arrives within 500 ms
  if (activeCmd != 'S' && (millis() - lastCmdMs > WATCHDOG_MS)) {
    brakeNow();
  }

  updateRamp();
}
