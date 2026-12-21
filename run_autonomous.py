import argparse
from collections import deque
import threading
import time
import cv2
import requests
from ultralytics import YOLO

# Exact class names matching optB best.pt
# ({0: STOP, 1: NO_ENTRY, 2: PEDESTRIAN_CROSSING, 3: TURN_LEFT, 4: TURN_RIGHT})
CLASS_STOP = "STOP"
CLASS_NO_ENTRY = "NO_ENTRY"
CLASS_PED = "PEDESTRIAN_CROSSING"
CLASS_LEFT = "TURN_LEFT"
CLASS_RIGHT = "TURN_RIGHT"

# Classroom settings (home checkpoint values: CONF_THRESH=0.72, DEBOUNCE=4/3, STREAM_STALE_SEC=0.80)
CONF_THRESH = (
    0.72  # Lowered for classroom lighting (raise to 0.50-0.65 if false hits appear)
)

DEBOUNCE_WINDOW = 2  # Across 2 UNIQUE camera frames (low-FPS safe)
DEBOUNCE_HITS = 1
HEARTBEAT_SEC = 0.20  # Keeps Uno 500 ms watchdog satisfied (~6.7 req/s)
STREAM_STALE_SEC = 1.80  # Brake if no new frame arrives for >1.8 s

# Per-class trigger distance (fraction of 240 px frame height)
MIN_BBOX_HEIGHT_RATIO = 0.15  # fallback default
CLASS_MIN_HEIGHT_RATIO = {
    CLASS_STOP: 0.15,  # ~36 px (~47-56 cm)
    CLASS_PED: 0.15,  # ~36 px (~47-56 cm)
    CLASS_LEFT: 0.18,  # ~43 px (~39-47 cm)
    CLASS_RIGHT: 0.18,  # ~43 px (~39-47 cm)
    CLASS_NO_ENTRY: 0.22,  # ~53 px (~32-38 cm)
}

SPEED_PWM = {
    "F": 95,  # Slow cruise (bump to 115-130 if motors buzz on the classroom floor)
    "C": 80,  # Slow pedestrian crawl (bump to 90-105 if sluggish)
    "B": 95,  # Straight reverse
    "K": 200,  # Reverse-right K-turn (only left side drives -> needs high torque)
    "L": 190,  # Left pivot (74.5% duty)
    "R": 190,  # Right pivot (74.5% duty)
    "S": None,  # Brake always uses 0
}

MANEUVERS = {
    CLASS_STOP: {
        "steps": [("S", 4.50)],
        "cooldown": 6.0,
    },
    CLASS_LEFT: {
        "steps": [("S", 0.25), ("L", 0.85), ("S", 0.20)],
        "cooldown": 2.5,
    },
    CLASS_RIGHT: {
        "steps": [("S", 0.25), ("R", 0.85), ("S", 0.20)],
        "cooldown": 2.5,
    },
    CLASS_PED: {
        "steps": [("S", 1.50), ("C", 3.00)],
        "cooldown": 4.5,
    },
    CLASS_NO_ENTRY: {
        # Stop -> reverse-right K-turn -> settle -> left pivot -> settle
        "steps": [("S", 0.35), ("K", 0.90), ("S", 0.25), ("L", 1.15), ("S", 0.20)],
        "cooldown": 4.5,
    },
}


class LatestFrameStream:
    """Continuously reads MJPEG, tracks unique frame IDs + timestamps, and auto-reconnects."""

    def __init__(self, stream_url: str):
        self.url = stream_url
        self.lock = threading.Lock()
        self.frame = None
        self.frame_id = 0
        self.last_frame_t = 0.0
        self.running = True
        self.thread = threading.Thread(target=self._reader, daemon=True)
        self.thread.start()

    def _open(self):
        cap = cv2.VideoCapture(self.url)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def _reader(self):
        cap = self._open()
        fail_count = 0
        while self.running:
            if cap is None or not cap.isOpened():
                time.sleep(0.3)
                cap = self._open()
                continue
            ok, frm = cap.read()
            if ok and frm is not None:
                fail_count = 0
                with self.lock:
                    self.frame = frm
                    self.frame_id += 1
                    self.last_frame_t = time.time()
            else:
                fail_count += 1
                if fail_count >= 5:
                    cap.release()
                    cap = None
                    fail_count = 0
                time.sleep(0.05)
        if cap is not None:
            cap.release()

    def read(self):
        with self.lock:
            if self.frame is None:
                return None, 0, 0.0
            return self.frame.copy(), self.frame_id, self.last_frame_t

    def stop(self):
        self.running = False
        self.thread.join(timeout=1.5)


class CommandSender:
    """Sends HTTP motor commands with live PWM override, heartbeat, and anti-flood retry spacing."""

    def __init__(self, base_url: str):
        self.base_url = base_url
        self.session = requests.Session()
        self.last_cmd = None
        self.last_pwm = None
        self.last_attempt_cmd = None
        self.last_attempt_pwm = None
        self.last_sent_t = 0.0

    def send(self, cmd: str, force: bool = False):
        now = time.time()
        pwm = SPEED_PWM.get(cmd)
        changed = (cmd != self.last_attempt_cmd) or (pwm != self.last_attempt_pwm)
        if force or changed or (now - self.last_sent_t) >= HEARTBEAT_SEC:
            self.last_attempt_cmd = cmd
            self.last_attempt_pwm = pwm
            params = {"c": cmd}
            if pwm is not None and cmd != "S":
                params["p"] = int(max(0, min(255, pwm)))
            try:
                resp = self.session.get(
                    f"{self.base_url}/cmd",
                    params=params,
                    headers={"Connection": "close"},
                    timeout=(0.35, 0.65),  # 0.35s connect, 0.65s read (was 0.25s)
                )
                if resp.status_code == 200:
                    self.last_sent_t = now
                    self.last_cmd = cmd
                    self.last_pwm = pwm
                else:
                    self.last_sent_t = time.time()
                    print(
                        f"[CMD ERR] HTTP {resp.status_code}: {resp.text.strip()} ({params})"
                    )
            except requests.RequestException as exc:
                self.last_sent_t = time.time()
                print(f"[CMD ERR] {exc} ({params})")


def main():
    parser = argparse.ArgumentParser(
        description="Autonomous 4WD Traffic Sign Controller"
    )
    parser.add_argument("--ip", required=True, help="ESP32-CAM IP address")
    parser.add_argument(
        "--weights",
        default=r"runs_finetune\yolov8n_merged_5class_optB\weights\best.pt",
        help="Path to fine-tuned YOLOv8n weights",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=416,
        help="416 matches training; try 320 for higher CPU FPS",
    )
    args = parser.parse_args()

    model = YOLO(args.weights)
    print("Loaded classes:", model.names)

    stream = LatestFrameStream(f"http://{args.ip}:81/stream")
    sender = CommandSender(f"http://{args.ip}")

    history = deque(maxlen=DEBOUNCE_WINDOW)
    cooldowns = {}  # {class_name: expire_timestamp}
    active_sign = None
    step_idx = 0
    step_end_t = 0.0
    manual_estop = False

    last_fid = 0
    last_cam_t = time.time()
    cam_fps = 0.0
    last_hud = None

    print("Running. Press [SPACE] to toggle E-Stop | [Q/ESC] to Quit.")

    try:
        while True:
            frame, fid, frame_t = stream.read()
            now = time.time()

            # 1. Fail-safe: brake if video stalls or drops > STREAM_STALE_SEC
            if frame is None or (now - frame_t) > STREAM_STALE_SEC:
                if active_sign is not None:
                    active_sign = None
                    history.clear()
                sender.send("S")
                if last_hud is not None:
                    stale_hud = last_hud.copy()
                    cv2.rectangle(
                        stale_hud, (0, 0), (stale_hud.shape[1], 42), (0, 0, 140), -1
                    )
                    cv2.putText(
                        stale_hud,
                        f"STREAM STALE > {STREAM_STALE_SEC:.1f}s -> BRAKED ('S')",
                        (6, 26),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.43,
                        (255, 255, 255),
                        1,
                    )
                    cv2.imshow("Autonomous 4WD Vision HUD", stale_hud)
                key = cv2.waitKey(10) & 0xFF
                if key == ord(" "):
                    manual_estop = not manual_estop
                    active_sign = None
                    history.clear()
                    sender.send("S", force=True)
                elif key in (ord("q"), 27):
                    break
                continue

            # 2. Skip YOLO + debounce on duplicate cached frames, keep heartbeat alive
            if fid == last_fid:
                if manual_estop:
                    sender.send("S")
                elif active_sign is not None:
                    steps = MANEUVERS[active_sign]["steps"]
                    if now >= step_end_t:
                        step_idx += 1
                        if step_idx < len(steps):
                            step_end_t = now + steps[step_idx][1]
                        else:
                            cooldowns[active_sign] = (
                                now + MANEUVERS[active_sign]["cooldown"]
                            )
                            active_sign = None
                            history.clear()
                    sender.send(steps[step_idx][0] if active_sign is not None else "F")
                else:
                    sender.send("F")

                key = cv2.waitKey(5) & 0xFF
                if key == ord(" "):
                    manual_estop = not manual_estop
                    active_sign = None
                    history.clear()
                    sender.send("S", force=True)
                elif key in (ord("q"), 27):
                    break
                continue

            # New unique frame -> compute true camera FPS
            dt = max(now - last_cam_t, 1e-4)
            last_cam_t = now
            last_fid = fid
            cam_fps = (
                (1.0 / dt) if cam_fps == 0.0 else (0.85 * cam_fps + 0.15 * (1.0 / dt))
            )

            fh, fw = frame.shape[:2]
            results = model.predict(
                frame,
                imgsz=args.imgsz,
                conf=CONF_THRESH,
                agnostic_nms=True,
                verbose=False,
            )[0]
            hud = results.plot()

            # Pick largest qualifying detection in frame
            candidate_cls = None
            best_ratio = 0.0
            for box in results.boxes:
                cls_name = model.names[int(box.cls[0])]
                _, y1, _, y2 = box.xyxy[0].tolist()
                h_ratio = (y2 - y1) / float(fh)
                min_ratio = CLASS_MIN_HEIGHT_RATIO.get(cls_name, MIN_BBOX_HEIGHT_RATIO)
                if h_ratio >= min_ratio and h_ratio > best_ratio:
                    best_ratio = h_ratio
                    candidate_cls = cls_name

            history.append(candidate_cls)
            now = (
                time.time()
            )  # Refresh after inference so step durations aren't cut short

            # Determine active motor command via FSM
            if manual_estop:
                state_label = "MANUAL_ESTOP"
                cmd = "S"
            elif active_sign is not None:
                steps = MANEUVERS[active_sign]["steps"]
                if now >= step_end_t:
                    step_idx += 1
                    if step_idx < len(steps):
                        step_end_t = now + steps[step_idx][1]
                    else:
                        cooldowns[active_sign] = (
                            now + MANEUVERS[active_sign]["cooldown"]
                        )
                        active_sign = None
                        history.clear()

                if active_sign is not None:
                    cmd = steps[step_idx][0]
                    state_label = f"EXEC:{active_sign}[{step_idx + 1}/{len(steps)}]"
                else:
                    cmd = "F"
                    state_label = "CRUISING"
            else:
                cmd = "F"
                state_label = "CRUISING"
                for cname in MANEUVERS:
                    if (
                        now >= cooldowns.get(cname, 0.0)
                        and history.count(cname) >= DEBOUNCE_HITS
                    ):
                        active_sign = cname
                        step_idx = 0
                        steps = MANEUVERS[cname]["steps"]
                        cmd = steps[0][0]
                        step_end_t = now + steps[0][1]
                        state_label = f"EXEC:{cname}[1/{len(steps)}]"
                        break

            # First frame of any command change sends immediately; repeats wait HEARTBEAT_SEC
            sender.send(cmd)

            # Render live telemetry HUD for demo verification
            cv2.rectangle(hud, (0, 0), (fw, 42), (15, 15, 15), -1)
            cv2.putText(
                hud,
                f"STATE: {state_label} | CMD: {cmd} | CAM_FPS: {cam_fps:.1f}",
                (6, 16),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.41,
                (0, 255, 150) if not manual_estop else (0, 80, 255),
                1,
            )
            cv2.putText(
                hud,
                f"TRIGGER: {candidate_cls or 'NONE'} ({best_ratio*100:.0f}% H)",
                (6, 34),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.40,
                (230, 230, 230),
                1,
            )
            last_hud = hud
            cv2.imshow("Autonomous 4WD Vision HUD", hud)

            key = cv2.waitKey(1) & 0xFF
            if key == ord(" "):
                manual_estop = not manual_estop
                active_sign = None
                history.clear()
                sender.send("S", force=True)
            elif key in (ord("q"), 27):
                break
    finally:
        sender.send("S", force=True)
        stream.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
