#include "esp_camera.h"
#include "esp_http_server.h"
#include <WiFi.h>
#include <ctype.h>
#include <string.h>

// === EDIT THESE TWO LINES ===
const char* WIFI_SSID     = "YOUR_WIFI_SSID";
const char* WIFI_PASSWORD = "YOUR_WIFI_PASSWORD";
// ============================

// Single-way UART bridge: ESP32-CAM GPIO 14 (TX) -> Arduino Uno Pin 2 (RX)
constexpr int TX_TO_UNO_PIN = 14;
HardwareSerial UnoSerial(2);

// AI Thinker ESP32-CAM pinout (OV2640)
#define PWDN_GPIO_NUM   32
#define RESET_GPIO_NUM  -1
#define XCLK_GPIO_NUM    0
#define SIOD_GPIO_NUM   26
#define SIOC_GPIO_NUM   27
#define Y9_GPIO_NUM     35
#define Y8_GPIO_NUM     34
#define Y7_GPIO_NUM     39
#define Y6_GPIO_NUM     36
#define Y5_GPIO_NUM     21
#define Y4_GPIO_NUM     19
#define Y3_GPIO_NUM     18
#define Y2_GPIO_NUM      5
#define VSYNC_GPIO_NUM  25
#define HREF_GPIO_NUM   23
#define PCLK_GPIO_NUM   22

#define PART_BOUNDARY "123456789000000000000987654321"
static const char* STREAM_CONTENT_TYPE = "multipart/x-mixed-replace;boundary=" PART_BOUNDARY;
static const char* STREAM_BOUNDARY     = "\r\n--" PART_BOUNDARY "\r\n";
static const char* STREAM_PART         = "Content-Type: image/jpeg\r\nContent-Length: %u\r\n\r\n";

httpd_handle_t cmdHttpd    = NULL;
httpd_handle_t streamHttpd = NULL;
bool cameraOk              = false;
unsigned long lastReconnectMs = 0;

bool isValidCmd(char c) {
  return (c == 'F' || c == 'C' || c == 'B' || c == 'L' || c == 'R' || c == 'S' || c == 'K');
}

void sendCmdToUno(char cmd, int pwm) {
  UnoSerial.print('#');
  UnoSerial.print(cmd);
  if (pwm >= 0) {
    UnoSerial.print(pwm);  // e.g. #F95\n
  }
  UnoSerial.print('\n');
  if (pwm >= 0) Serial.printf("[CMD] -> #%c%d\n", cmd, pwm);
  else          Serial.printf("[CMD] -> #%c\n", cmd);
}

static esp_err_t root_handler(httpd_req_t* req) {
  const char* msg =
    "ESP32-CAM Robot Bridge Ready\n"
    "Command: GET /cmd?c=<F|C|B|L|R|S|K>[&p=0..255] (port 80)\n"
    "Stream : GET /stream (port 81)\n";
  httpd_resp_set_type(req, "text/plain");
  return httpd_resp_send(req, msg, HTTPD_RESP_USE_STRLEN);
}

static esp_err_t cmd_handler(httpd_req_t* req) {
  char query[32];
  char param[8];
  char pwmStr[8];

  if (httpd_req_get_url_query_str(req, query, sizeof(query)) != ESP_OK ||
      httpd_query_key_value(query, "c", param, sizeof(param)) != ESP_OK ||
      strlen(param) != 1) {
    return httpd_resp_send_err(req, HTTPD_400_BAD_REQUEST, "Use /cmd?c=<F|C|B|L|R|S|K>[&p=0..255]");
  }

  char cmd = (char)toupper((unsigned char)param[0]);
  if (!isValidCmd(cmd)) {
    return httpd_resp_send_err(req, HTTPD_400_BAD_REQUEST, "Invalid command char");
  }

  int pwm = -1;
  if (httpd_query_key_value(query, "p", pwmStr, sizeof(pwmStr)) == ESP_OK && strlen(pwmStr) > 0) {
    for (size_t i = 0; pwmStr[i] != '\0'; i++) {
      if (!isdigit((unsigned char)pwmStr[i])) {
        return httpd_resp_send_err(req, HTTPD_400_BAD_REQUEST, "PWM 'p' must be 0..255");
      }
    }
    pwm = atoi(pwmStr);
    if (pwm > 255) pwm = 255;
  }

  sendCmdToUno(cmd, pwm);

  char resp[16];
  if (pwm >= 0) snprintf(resp, sizeof(resp), "OK:%c:%d", cmd, pwm);
  else          snprintf(resp, sizeof(resp), "OK:%c", cmd);
  httpd_resp_set_type(req, "text/plain");
  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
  return httpd_resp_send(req, resp, HTTPD_RESP_USE_STRLEN);
}


static esp_err_t stream_handler(httpd_req_t* req) {
  if (!cameraOk) {
    return httpd_resp_send_err(req, HTTPD_500_INTERNAL_SERVER_ERROR, "Camera init failed");
  }

  char partBuf[128];
  esp_err_t res = httpd_resp_set_type(req, STREAM_CONTENT_TYPE);
  if (res != ESP_OK) return res;
  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");

  while (true) {
    camera_fb_t* fb = esp_camera_fb_get();
    if (!fb) {
      delay(5);
      continue;
    }
    if (fb->format != PIXFORMAT_JPEG) {
      esp_camera_fb_return(fb);
      continue;
    }

    size_t hlen = snprintf(partBuf, sizeof(partBuf), STREAM_PART, (unsigned int)fb->len);
    res = httpd_resp_send_chunk(req, STREAM_BOUNDARY, strlen(STREAM_BOUNDARY));
    if (res == ESP_OK) {
      res = httpd_resp_send_chunk(req, partBuf, hlen);
    }
    if (res == ESP_OK) {
      res = httpd_resp_send_chunk(req, (const char*)fb->buf, fb->len);
    }
    esp_camera_fb_return(fb);

    if (res != ESP_OK) {
      break;
    }
  }
  return res;
}

void startServers() {
  // Port 80: / and /cmd
  httpd_config_t cmdCfg = HTTPD_DEFAULT_CONFIG();
  cmdCfg.server_port    = 80;
  cmdCfg.ctrl_port      = 32768;
  cmdCfg.stack_size     = 4096;

  httpd_uri_t rootUri = { "/",    HTTP_GET, root_handler, NULL };
  httpd_uri_t cmdUri  = { "/cmd", HTTP_GET, cmd_handler,  NULL };

  if (httpd_start(&cmdHttpd, &cmdCfg) == ESP_OK) {
    httpd_register_uri_handler(cmdHttpd, &rootUri);
    httpd_register_uri_handler(cmdHttpd, &cmdUri);
    Serial.println("Command server started on port 80 (/cmd)");
  } else {
    Serial.println("ERROR: Failed to start command server");
  }

  // Port 81: /stream (separate server task so streaming never blocks /cmd)
  httpd_config_t streamCfg = HTTPD_DEFAULT_CONFIG();
  streamCfg.server_port    = 81;
  streamCfg.ctrl_port      = 32769;
  streamCfg.stack_size     = 8192;

  httpd_uri_t streamUri = { "/stream", HTTP_GET, stream_handler, NULL };

  if (httpd_start(&streamHttpd, &streamCfg) == ESP_OK) {
    httpd_register_uri_handler(streamHttpd, &streamUri);
    Serial.println("Stream server started on port 81 (/stream)");
  } else {
    Serial.println("ERROR: Failed to start stream server");
  }
}

bool initCamera() {
  camera_config_t config = {};
  config.ledc_channel = LEDC_CHANNEL_0;
  config.ledc_timer   = LEDC_TIMER_0;
  config.pin_d0       = Y2_GPIO_NUM;
  config.pin_d1       = Y3_GPIO_NUM;
  config.pin_d2       = Y4_GPIO_NUM;
  config.pin_d3       = Y5_GPIO_NUM;
  config.pin_d4       = Y6_GPIO_NUM;
  config.pin_d5       = Y7_GPIO_NUM;
  config.pin_d6       = Y8_GPIO_NUM;
  config.pin_d7       = Y9_GPIO_NUM;
  config.pin_xclk     = XCLK_GPIO_NUM;
  config.pin_pclk     = PCLK_GPIO_NUM;
  config.pin_vsync    = VSYNC_GPIO_NUM;
  config.pin_href     = HREF_GPIO_NUM;
  config.pin_sccb_sda = SIOD_GPIO_NUM;
  config.pin_sccb_scl = SIOC_GPIO_NUM;
  config.pin_pwdn     = PWDN_GPIO_NUM;
  config.pin_reset    = RESET_GPIO_NUM;
  config.xclk_freq_hz = 20000000;
  config.pixel_format = PIXFORMAT_JPEG;
  config.frame_size   = FRAMESIZE_QVGA;  // 320x240 native matches OV2640 dataset
  config.jpeg_quality = 12;

  if (psramFound()) {
    config.fb_count    = 2;
    config.fb_location = CAMERA_FB_IN_PSRAM;
    config.grab_mode   = CAMERA_GRAB_LATEST;  // Low latency for live inference
  } else {
    config.fb_count    = 1;
    config.fb_location = CAMERA_FB_IN_DRAM;
    config.grab_mode   = CAMERA_GRAB_WHEN_EMPTY;
  }

  esp_err_t err = esp_camera_init(&config);
  if (err != ESP_OK) {
    Serial.printf("ERROR: Camera init failed (0x%x). /cmd will still run.\n", err);
    return false;
  }
  return true;
}

void setup() {
  Serial.begin(115200);
  delay(300);

  // TX-only UART on GPIO 14 at 9600 baud (matches uno_motor_controller.ino)
  UnoSerial.begin(9600, SERIAL_8N1, -1, TX_TO_UNO_PIN);
  sendCmdToUno('S', -1);

  cameraOk = initCamera();

  WiFi.mode(WIFI_STA);
  WiFi.setSleep(false);  // Reduces latency spikes and dropped /cmd packets
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  WiFi.setTxPower(WIFI_POWER_11dBm);  // Lower peak TX spikes; try WIFI_POWER_8_5dBm if still browning out
  Serial.print("Connecting to Wi-Fi");
  while (WiFi.status() != WL_CONNECTED) {
    delay(500);
    Serial.print(".");
  }
  Serial.println();
  Serial.print("ESP32-CAM IP: ");
  Serial.println(WiFi.localIP());
  Serial.printf("Stream URL  : http://%s:81/stream\n", WiFi.localIP().toString().c_str());
  Serial.printf("Cmd URL     : http://%s/cmd?c=S\n",   WiFi.localIP().toString().c_str());

  startServers();
}

void loop() {
  if (WiFi.status() != WL_CONNECTED && (millis() - lastReconnectMs > 5000)) {
    lastReconnectMs = millis();
    Serial.println("Wi-Fi lost, reconnecting...");
    WiFi.reconnect();
  }
  delay(200);
}
