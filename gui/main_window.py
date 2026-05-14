import sys
import os
import time
import json
import math
import threading
import queue
import zmq
import cv2
import numpy as np

from PySide6.QtUiTools import QUiLoader
from PySide6.QtCore import QTimer, QFile, Qt, QEvent, QObject
from PySide6.QtGui import QImage, QPixmap, QGuiApplication

from drowsiness.detector import DrowsinessDetector
from road.yolo_detector import RoadDetector
from fsm.state_machine import FSM

try:
    import winsound

    def beep():
        winsound.Beep(1200, 120)
except Exception:
    def beep():
        pass


UI_FILE = "driversense.ui"

STYLE = """
QMainWindow { background: #0b0f1a; }

QFrame {
  background: #12182a;
  border: 1px solid #26304a;
  border-radius: 12px;
}

QLabel { color: #e6e8ef; font-size: 14px; }
#labelRisk { font-size: 18px; font-weight: 700; color: #ffcc66; }
#labelDecisionTitle, #labelControlsTitle, #labelObjectsTitle, #labelDrowsyTitle {
  font-size: 14px; font-weight: 800; letter-spacing: 1px;
  color: #f1f4ff;
}

QTextEdit {
  background: #0e1426;
  border: 1px solid #2b3552;
  border-radius: 10px;
  color: #e6e8ef;
  font-size: 14px;
  padding: 8px;
}

QListWidget {
  background: #0e1426;
  border: 1px solid #2b3552;
  border-radius: 10px;
  color: #e6e8ef;
  font-size: 14px;
}

QPushButton {
  background: #1c2642;
  border: 1px solid #2b3552;
  border-radius: 10px;
  padding: 10px 12px;
  color: #e6e8ef;
  font-weight: 700;
}
QPushButton:hover { background: #243155; }

QToolButton {
  background: #1c2642;
  border: 1px solid #2b3552;
  border-radius: 28px;
  color: #e6e8ef;
  font-weight: 700;
}
"""


def clamp(x, a, b):
    return max(a, min(b, x))


class SimpleCentroidTracker:
    def __init__(self, max_distance=85.0, ttl_frames=12):
        self.max_distance = float(max_distance)
        self.ttl_frames   = int(ttl_frames)
        self.next_id      = 1
        self.tracks       = {}

    def _center(self, xyxy):
        x1, y1, x2, y2 = xyxy
        return ((float(x1) + float(x2)) * 0.5, (float(y1) + float(y2)) * 0.5)

    def update(self, detections):
        for tid in list(self.tracks.keys()):
            self.tracks[tid]["age"] += 1
            if self.tracks[tid]["age"] > self.ttl_frames:
                del self.tracks[tid]

        for det in detections:
            det["track_id"] = None

        if not detections:
            return detections

        for det in sorted(detections, key=lambda d: d.get("conf", 0.0), reverse=True):
            cx, cy = self._center(det["xyxy"])
            best_tid = None
            best_d   = None

            for tid, tr in self.tracks.items():
                if tr["name"] != det["name"]:
                    continue
                d = math.hypot(cx - tr["cx"], cy - tr["cy"])
                if d <= self.max_distance and (best_d is None or d < best_d):
                    best_tid = tid
                    best_d   = d

            if best_tid is None:
                tid = self.next_id
                self.next_id += 1
                self.tracks[tid] = {"cx": cx, "cy": cy, "name": det["name"], "age": 0}
                det["track_id"] = tid
            else:
                self.tracks[best_tid]["cx"]   = cx
                self.tracks[best_tid]["cy"]   = cy
                self.tracks[best_tid]["name"] = det["name"]
                self.tracks[best_tid]["age"]  = 0
                det["track_id"] = best_tid

        return detections


class MainWindow(QObject):
    def __init__(self):
        super().__init__()

        loader   = QUiLoader()
        base_dir = os.path.dirname(os.path.abspath(__file__))
        ui_path  = os.path.join(base_dir, UI_FILE)

        ui_file = QFile(ui_path)
        if not ui_file.open(QFile.ReadOnly):
            print(f"❌ UI introuvable: {ui_path}")
            sys.exit(1)

        self.ui = loader.load(ui_file)
        ui_file.close()

        self.ui.setStyleSheet(STYLE)
        self.ui.showMaximized()
        self.ui.setFocusPolicy(Qt.StrongFocus)
        self.ui.activateWindow()
        self.ui.raise_()
        self.ui.setFocus()
        self.ui.installEventFilter(self)
        self._fit_ui_to_screen()

        try:
            project_dir = os.path.dirname(base_dir)
            logo_path   = os.path.join(project_dir, "assets", "logo.png")
            if os.path.exists(logo_path) and hasattr(self.ui, "lblLogo"):
                self.ui.lblLogo.setPixmap(QPixmap(logo_path))
                self.ui.lblLogo.setScaledContents(True)
            else:
                print("⚠️ Logo introuvable:", logo_path)
        except Exception as e:
            print("⚠️ Logo error:", e)

        self.drowsy  = DrowsinessDetector()
        self.road    = RoadDetector()
        self.tracker = SimpleCentroidTracker(max_distance=90.0, ttl_frames=14)

        self.fsm = FSM(
            suspect_closed_s=2.0,          # Suspicion after 2 s eyes closed
            confirm_closed_s=5.0,          # Confirmation after 5 s (legacy fallback)
            alert_seconds=0.0,             # No countdown: AUTOPILOT starts at exactly 5 s
            min_stop_distance_m=2.0,
            min_perception_confidence=0.60,
        )

        self.cap_driver = cv2.VideoCapture(1)

        self.ctx = zmq.Context()

        self.pub_cmd = self.ctx.socket(zmq.PUB)
        self.pub_cmd.connect("tcp://127.0.0.1:5557")

        self.sub_video = self.ctx.socket(zmq.SUB)
        self.sub_video.connect("tcp://127.0.0.1:5558")
        self.sub_video.setsockopt(zmq.SUBSCRIBE, b"FRAME_COCKPIT")
        self.sub_video.setsockopt(zmq.SUBSCRIBE, b"FRAME_TOP")
        self.sub_video.setsockopt(zmq.SUBSCRIBE, b"FRAME_ROAD")
        self.sub_video.setsockopt(zmq.SUBSCRIBE, b"METRIC")
        try:
            self.sub_video.setsockopt(zmq.CONFLATE, 1)
        except Exception:
            pass

        self.sub_status = self.ctx.socket(zmq.SUB)
        self.sub_status.connect("tcp://127.0.0.1:5559")
        self.sub_status.setsockopt_string(zmq.SUBSCRIBE, "")
        try:
            self.sub_status.setsockopt(zmq.CONFLATE, 1)
        except Exception:
            pass

        # --- Video buffers ---
        self.frame_cockpit = None
        self.frame_top     = None
        self.frame_road    = None

        # --- Road / perception data ---
        self.last_lane_result   = {}
        self.cached_road_result = {}
        self.road_skip_count    = 0
        self.nearest_vehicle_m  = None
        self.ego_speed_kmh      = 0.0

        # --- Bridge state ---
        self.phase           = "NORMAL_MANUAL"
        self.bridge_mode     = "MANUAL"
        self.hazard_on       = False
        self.bridge_message  = ""

        # Lane-aware state (updated via ZMQ from bridge + camera publisher)
        self.current_lane = 1
        self.total_lanes  = 1

        # One-shot lane-change signal from bridge
        self.lane_change_done = False

        # Right lane status from CARLA (truth source)
        self.bridge_right_lane_free    = None   # None = not yet received
        self.bridge_right_lane_exists  = None   # None = not yet received

        # Full-stop flag from bridge
        self.bridge_stopped = False

        # Additional bridge ADAS status fields
        self.bridge_lane_change_in_progress = False
        self.bridge_braking_in_progress     = False
        self.bridge_perception_confidence   = 1.0
        self.bridge_drowsiness_confirmed    = False

        # Camera publisher perception fields
        self.cam_right_side_occupied      = False
        self.cam_front_obstacle_present   = False
        self.cam_perception_confidence    = 1.0
        self.cam_right_lane_free_estimate = None

        # --- UI timing ---
        self.last_beep_t  = 0.0
        self.last_fps_time = time.time()
        self.frame_count  = 0
        self.brake_sent   = False

        # --- Keyboard state ---
        self.keys_down      = set()
        self.manual_control = {
            "throttle": 0.0, "steer": 0.0, "brake": 0.0,
            "reverse": False, "hand_brake": False,
        }

        if hasattr(self.ui, "btnResetScene"):
            try:
                self.ui.btnResetScene.clicked.connect(self.reset_scene)
            except Exception:
                pass

        # --- Background road-detector thread ---
        # YOLO / CLRNet can take 200-500 ms per frame.
        # Running it on a background thread keeps the Qt event loop
        # (keyboard, ZMQ receive, draw) fully responsive at all times.
        self._road_input_q  = queue.Queue(maxsize=2)   # frames waiting to be processed
        self._road_result_q = queue.Queue(maxsize=2)   # results ready for the main thread
        self._road_thread    = threading.Thread(
            target=self._road_detect_loop, daemon=True, name="RoadDetector"
        )
        self._road_thread.start()

        self.send_cmd("MANUAL_MODE")

        # Fast timer: sends keyboard/manual commands at ~30 ms (≈ 33 Hz)
        # This is completely independent of the heavy 100 ms update tick.
        self._ctrl_timer = QTimer()
        self._ctrl_timer.timeout.connect(self._send_control_tick)
        self._ctrl_timer.start(30)

        # Main system update timer (100 ms)
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_system)
        self.timer.start(100)

    # ------------------------------------------------------------------
    # Background road-detector thread
    # ------------------------------------------------------------------

    def _road_detect_loop(self):
        """Runs in a daemon thread. Pulls frames, runs YOLO/CLRNet, pushes results."""
        while True:
            try:
                frame = self._road_input_q.get(timeout=1.0)
                if frame is None:    # poison-pill to stop thread
                    break
                result = self.road.detect(frame) or {}
                # Discard old result if queue is full (keep only the latest)
                try:
                    self._road_result_q.get_nowait()
                except queue.Empty:
                    pass
                self._road_result_q.put(result)
            except queue.Empty:
                pass
            except Exception as e:
                print("⚠️ RoadDetector thread error:", e)

    # ------------------------------------------------------------------
    # Fast manual-control tick (30 ms)
    # ------------------------------------------------------------------

    def _send_control_tick(self):
        """Called every 30 ms. Sends keyboard state to bridge when in MANUAL mode."""
        if self.bridge_mode != "AUTOPILOT":
            self._compute_manual_from_keys()
            self.send_cmd("MANUAL_CONTROL", **self.manual_control)

    # ------------------------------------------------------------------
    # Event filter (keyboard)
    # ------------------------------------------------------------------

    def eventFilter(self, obj, event):
        if event.type() == QEvent.KeyPress:
            self.on_key_press(event)
            return True
        if event.type() == QEvent.KeyRelease:
            self.on_key_release(event)
            return True
        return QObject.eventFilter(self, obj, event)

    def on_key_press(self, event):
        key = event.key()
        self.keys_down.add(key)

        if key == Qt.Key_R:
            self.reset_scene()
        elif key == Qt.Key_M:
            self.send_cmd("MANUAL_MODE")
            self.brake_sent = False
        # Send manual control immediately on every key press (no 100ms wait)
        # This makes the car respond instantly to arrow keys.
        elif self.bridge_mode != "AUTOPILOT":
            self._compute_manual_from_keys()
            self.send_cmd("MANUAL_CONTROL", **self.manual_control)

    def on_key_release(self, event):
        key = event.key()
        if key in self.keys_down:
            self.keys_down.remove(key)
        # On key release, immediately send zero-throttle/brake to stop car
        if self.bridge_mode != "AUTOPILOT":
            self._compute_manual_from_keys()
            self.send_cmd("MANUAL_CONTROL", **self.manual_control)

    def _compute_manual_from_keys(self):
        throttle   = 0.0
        steer      = 0.0
        brake      = 0.0
        hand_brake = False
        reverse    = False

        if Qt.Key_Up in self.keys_down:
            throttle = 0.55
            reverse  = False

        if Qt.Key_Down in self.keys_down:
            if abs(float(self.ego_speed_kmh)) < 0.5:
                throttle = 0.45
                reverse  = True
            else:
                brake = 0.55

        if Qt.Key_Left  in self.keys_down:
            steer = -0.45
        if Qt.Key_Right in self.keys_down:
            steer =  0.45

        if Qt.Key_Space in self.keys_down:
            hand_brake = True
            brake      = 1.0
            throttle   = 0.0

        self.manual_control = {
            "throttle": throttle, "steer": steer, "brake": brake,
            "reverse": reverse, "hand_brake": hand_brake,
        }

    # ------------------------------------------------------------------
    # ZMQ helpers
    # ------------------------------------------------------------------

    def send_cmd(self, action, **extra):
        payload = {"action": action}
        payload.update(extra)
        try:
            self.pub_cmd.send_string(json.dumps(payload))
        except Exception as e:
            print("⚠️ send_cmd error:", e)

    def send_manual_control(self):
        self._compute_manual_from_keys()
        self.send_cmd("MANUAL_CONTROL", **self.manual_control)

    # ------------------------------------------------------------------
    # Scene reset
    # ------------------------------------------------------------------

    def reset_scene(self):
        """Reset CARLA scene and return to MANUAL mode."""
        try:
            # Send RESET_SCENE first, then MANUAL_MODE after a short gap.
            # Using a QTimer to spread the two ZMQ messages so neither is lost.
            self.send_cmd("RESET_SCENE")
            QTimer.singleShot(200, lambda: self.send_cmd("MANUAL_MODE"))
            QTimer.singleShot(400, lambda: self.send_cmd("MANUAL_MODE"))  # redundant safety

            self.fsm.reset()
            self.drowsy.reset()
            self.brake_sent = False

            try:
                self.cap_driver.set(cv2.CAP_PROP_POS_FRAMES, 0)
            except Exception:
                pass

            self.bridge_mode  = "MANUAL"
            self.phase        = "NORMAL_MANUAL"
            self.hazard_on    = False
            self.bridge_message = "Scène réinitialisée - mode manuel"
            self.keys_down.clear()

            self.frame_cockpit = None
            self.frame_road    = None
            self.frame_top     = None

            self.current_lane              = 1
            self.total_lanes               = 1
            self.lane_change_done          = False
            self.bridge_right_lane_free    = None
            self.bridge_right_lane_exists  = None
            self.bridge_stopped            = False
            self.bridge_lane_change_in_progress = False
            self.bridge_braking_in_progress     = False
            self.bridge_drowsiness_confirmed    = False
            self.cam_right_side_occupied        = False
            self.cam_front_obstacle_present     = False
            self.cam_right_lane_free_estimate   = None

            self.manual_control = {
                "throttle": 0.0, "steer": 0.0, "brake": 0.0,
                "reverse": False, "hand_brake": False,
            }
            # Flush stale road-detect results
            while not self._road_result_q.empty():
                try:
                    self._road_result_q.get_nowait()
                except queue.Empty:
                    break
            self.cached_road_result = {}
            print("🔄 Scène réinitialisée - retour mode MANUEL")
        except Exception as e:
            print("⚠️ reset_scene error:", e)

    # ------------------------------------------------------------------
    # Frame helpers
    # ------------------------------------------------------------------

    def _show_frame_in_label(self, frame, label):
        if frame is None:
            return
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch  = frame_rgb.shape
        qimg = QImage(frame_rgb.data, w, h, ch * w, QImage.Format_RGB888)
        pix  = QPixmap.fromImage(qimg)
        ww   = max(10, label.width())
        hh   = max(10, label.height())
        pix  = pix.scaled(ww, hh, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        label.setPixmap(pix)

    # ------------------------------------------------------------------
    # ZMQ receive loop
    # ------------------------------------------------------------------

    def _recv_latest(self):
        # --- Video + metrics socket ---
        while True:
            try:
                parts = self.sub_video.recv_multipart(flags=zmq.NOBLOCK)
                topic = parts[0]

                if topic in (b"FRAME_COCKPIT", b"FRAME_TOP", b"FRAME_ROAD"):
                    arr   = np.frombuffer(parts[1], dtype=np.uint8)
                    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                    if frame is None:
                        continue
                    if topic == b"FRAME_COCKPIT":
                        self.frame_cockpit = frame
                    elif topic == b"FRAME_TOP":
                        self.frame_top = frame
                    else:
                        self.frame_road = frame

                elif topic == b"METRIC":
                    try:
                        payload = json.loads(parts[1].decode("utf-8", errors="ignore"))
                        self.nearest_vehicle_m = payload.get("nearest_vehicle_m", self.nearest_vehicle_m)
                        self.ego_speed_kmh     = float(payload.get("ego_speed_kmh", self.ego_speed_kmh))
                        self.current_lane      = int(payload.get("current_lane", self.current_lane))
                        self.total_lanes       = int(payload.get("total_lanes",  self.total_lanes))

                        # --- New perception fields from camera publisher ---
                        if "right_lane_free_estimate" in payload:
                            self.cam_right_lane_free_estimate = bool(payload["right_lane_free_estimate"])
                        if "right_side_occupied" in payload:
                            self.cam_right_side_occupied = bool(payload["right_side_occupied"])
                        if "front_obstacle_present" in payload:
                            self.cam_front_obstacle_present = bool(payload["front_obstacle_present"])
                        if "perception_confidence" in payload:
                            self.cam_perception_confidence = float(payload["perception_confidence"])
                    except Exception:
                        pass

            except zmq.Again:
                break
            except Exception:
                break

        # --- Bridge status socket ---
        while True:
            try:
                msg  = self.sub_status.recv_string(flags=zmq.NOBLOCK)
                data = json.loads(msg)
                self.phase        = data.get("phase",   self.phase)
                self.bridge_mode  = data.get("mode",    self.bridge_mode)
                self.hazard_on    = bool(data.get("hazard", self.hazard_on))
                self.bridge_message = data.get("message", self.bridge_message)

                # Lane-aware (bridge is truth source)
                if "current_lane" in data:
                    self.current_lane = int(data["current_lane"])
                if "total_lanes" in data:
                    self.total_lanes = int(data["total_lanes"])

                # One-shot lane-change signal (latch until FSM consumes it)
                if data.get("lane_change_done", False):
                    self.lane_change_done = True

                # Right-lane status from CARLA
                if "right_lane_free" in data and data["right_lane_free"] is not None:
                    self.bridge_right_lane_free = bool(data["right_lane_free"])
                if "right_lane_exists" in data and data["right_lane_exists"] is not None:
                    self.bridge_right_lane_exists = bool(data["right_lane_exists"])

                # Full-stop flag
                if "stopped" in data:
                    self.bridge_stopped = bool(data["stopped"])

                # New ADAS bridge fields
                if "lane_change_in_progress" in data:
                    self.bridge_lane_change_in_progress = bool(data["lane_change_in_progress"])
                if "braking_in_progress" in data:
                    self.bridge_braking_in_progress = bool(data["braking_in_progress"])
                if "perception_confidence" in data:
                    self.bridge_perception_confidence = float(data["perception_confidence"])
                if "drowsiness_confirmed" in data:
                    self.bridge_drowsiness_confirmed = bool(data["drowsiness_confirmed"])

            except zmq.Again:
                break
            except Exception:
                break

    # ------------------------------------------------------------------
    # Drawing helpers
    # ------------------------------------------------------------------

    def _draw_yolo(self, frame, detections):
        out = frame.copy()
        for det in detections:
            x1, y1, x2, y2 = det["xyxy"]
            conf = det["conf"]
            name = det["name"]
            tid  = det.get("track_id")
            in_right = det.get("in_right_zone", False)
            color = (0, 0, 255) if in_right else (0, 255, 0)
            label = (f"ID {tid} | {name} {conf*100:.0f}%"
                     if tid is not None
                     else f"{name} {conf*100:.0f}%")
            cv2.rectangle(out, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
            cv2.putText(out, label, (int(x1), max(20, int(y1) - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.58, color, 2)
        return out

    def _draw_lane_overlay(self, frame, road_result):
        out   = frame.copy()
        drawn = False
        if not isinstance(road_result, dict):
            return out, drawn

        lane_overlay = road_result.get("lane_overlay")
        if isinstance(lane_overlay, np.ndarray) and lane_overlay.shape[:2] == out.shape[:2]:
            out   = cv2.addWeighted(out, 0.78, lane_overlay, 0.60, 0.0)
            drawn = True

        for key in ("lanes", "lane_points", "polylines", "lane_polylines"):
            lanes = road_result.get(key)
            if not lanes:
                continue
            for lane in lanes:
                pts = None
                if isinstance(lane, dict):
                    if "points" in lane:
                        pts = lane["points"]
                    elif "xy" in lane:
                        pts = lane["xy"]
                    elif "xs" in lane and "ys" in lane:
                        pts = list(zip(lane["xs"], lane["ys"]))
                else:
                    pts = lane
                if pts is None:
                    continue
                arr = np.array(pts, dtype=np.int32).reshape((-1, 1, 2))
                if arr.shape[0] >= 2:
                    cv2.polylines(out, [arr], False, (255, 255, 0), 3)
                    drawn = True

        lane_model  = str(road_result.get("lane_model", "CLRNet" if drawn else ""))
        lane_status = str(road_result.get("lane_status", ""))
        if drawn:
            cv2.putText(out, f"Lane model: {lane_model or 'CLRNet'}", (20, 138),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 0), 2)
        elif lane_status:
            cv2.putText(out, lane_status, (20, 138),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.60, (180, 180, 0), 2)

        return out, drawn

    def _estimate_distance_m(self, bbox_xyxy, frame_w, frame_h):
        x1, y1, x2, y2 = bbox_xyxy
        box_h = max(1.0, float(y2 - y1))
        ratio = box_h / float(frame_h)
        dist  = 12.0 / (ratio * 10.0 + 0.8)
        return float(clamp(dist, 1.0, 80.0))

    def _progress_bar(self, remain, total=2.0, width=12):
        if remain is None:
            return ""
        done   = max(0.0, min(1.0, (total - remain) / total))
        filled = int(round(done * width))
        return "█" * filled + "░" * (width - filled)

    def _fit_ui_to_screen(self):
        try:
            screen = QGuiApplication.primaryScreen()
            if screen is None:
                return
            geo      = screen.availableGeometry()
            margin_w = 20
            margin_h = 20
            target_w = max(1000, geo.width()  - margin_w)
            target_h = max(700,  geo.height() - margin_h)

            try:
                self.ui.resize(target_w, target_h)
            except Exception:
                pass
            try:
                x = geo.x() + max(0, (geo.width()  - target_w) // 2)
                y = geo.y() + max(0, (geo.height() - target_h) // 2)
                self.ui.move(x, y)
            except Exception:
                pass

            for name, min_h in (
                ("lblDriverVideo", 260),
                ("lblRoadVideo",   300),
                ("lblEyeLeft",     120),
                ("lblEyeRight",    120),
            ):
                w = getattr(self.ui, name, None)
                if w is not None:
                    try:
                        w.setMinimumHeight(min_h)
                    except Exception:
                        pass
        except Exception as e:
            print("⚠️ _fit_ui_to_screen error:", e)

    def _friendly_phase(self, phase):
        mapping = {
            "NORMAL_MANUAL":             "Conduite manuelle",
            "DRIVING":                   "Conduite normale",
            "DROWSINESS_SUSPECTED":      "Somnolence suspectée",
            "DROWSINESS_CONFIRMED_ALERT": "Somnolence confirmée + alerte",
            "KEEP_LANE_SLOWDOWN":        "Maintien de voie + ralentissement",
            "CHECK_RIGHT_LANE":          "Vérification voie droite",
            "CHANGE_ONE_RIGHT":          "Changement d'une voie à droite",
            "ALIGN_IN_LANE":             "Alignement dans la voie",
            "REPEAT_TO_RIGHTMOST":       "Répéter jusqu'à la voie la plus à droite",
            "GRADUAL_BRAKE":             "Freinage progressif",
            "STOPPED_HAZARD":            "Arrêt complet + warnings",
            "STOPPED":                   "Arrêt complet",
            "IDLE":                      "Attente",
        }
        return mapping.get(str(phase), str(phase))

    # ------------------------------------------------------------------
    # ADAS status panel builder
    # ------------------------------------------------------------------

    def _build_adas_panel(self, state, info, drowsy_det, right_lane_free_for_fsm,
                          eyes_closed_sec, both_eyes_closed, road_result):
        """
        Build the structured ADAS safety monitor text block displayed in
        the labelDecisionTitle widget.
        """
        ctrl_mode       = info.get("control_mode", "MANUAL")
        autopilot_req   = info.get("autopilot_requested", False)
        safety_active   = info.get("safety_process_active", False)
        fsm_confirmed   = info.get("drowsiness_confirmed", False)
        fsm_suspected   = info.get("drowsiness_suspected", False)
        confidence      = info.get("drowsiness_confidence", 0.0)
        det_reliable    = info.get("detection_reliable", True)
        smoothed_score  = drowsy_det.get("smoothed_drowsiness_score", 0.0)
        drowsy_score    = drowsy_det.get("drowsy_score", 0)

        current_lane    = info.get("current_lane", self.current_lane)
        total_lanes     = info.get("total_lanes",  self.total_lanes)
        rightmost       = info.get("rightmost_lane_reached", False)
        right_exists    = info.get("right_lane_exists", False)
        lane_chg_ip     = info.get("lane_change_in_progress", False) or self.bridge_lane_change_in_progress
        braking_ip      = info.get("braking_in_progress",     False) or self.bridge_braking_in_progress
        fail_count      = info.get("right_check_fail_count", 0)
        max_checks      = 5
        fallback        = info.get("fallback_stop_triggered", False)
        countdown_s     = info.get("countdown_s", None)
        why             = info.get("why", "")
        tl              = info.get("timeline", {})

        dmin     = info.get("nearest_vehicle_m", None)
        min_dist = info.get("min_stop_distance_m", 2.0)
        dist_ok  = (dmin is None) or (dmin >= min_dist)

        perception_conf = max(self.bridge_perception_confidence, self.cam_perception_confidence)
        right_side_occ  = self.cam_right_side_occupied
        front_obs       = self.cam_front_obstacle_present

        # --- Section: Mode & State ---
        mode_label = "🤖 AUTOPILOT" if autopilot_req or self.bridge_mode == "AUTOPILOT" else "👤 MANUAL"
        lines = [
            "── ADAS SAFETY MONITOR ──────────────────────",
            f"  MODE     : {mode_label}   |   FSM: {state}",
            f"  Bridge   : {self.bridge_mode}   Phase: {self.phase}",
            "",
        ]

        # --- Section: Drowsiness ---
        if fsm_confirmed:
            drow_status = f"CONFIRMED ✅  (confidence {confidence*100:.0f}%)"
        elif fsm_suspected:
            drow_status = f"SUSPECTED ⚠️  (confidence {confidence*100:.0f}%)"
        else:
            drow_status = "AWAKE 😴→😊"
        reliability = "YES" if det_reliable else "NO ⚠️"
        lines += [
            "── DROWSINESS ────────────────────────────────",
            f"  Status   : {drow_status}",
            f"  Reliable : {reliability}   |   Score raw: {drowsy_score}   Smoothed: {smoothed_score:.1f}",
            f"  Eyes cl. : {eyes_closed_sec:.1f}s  (both={both_eyes_closed})   "
            f"Confirm gate: {self.fsm.confirm_closed_s:.0f}s",
            "",
        ]

        # --- Section: Lane ---
        if rightmost:
            lane_target = "RIGHTMOST ✅"
        else:
            remaining = current_lane - 1
            lane_target = f"→ lane {current_lane - 1}  ({remaining} change(s) to go)"
        right_status = "FREE ✅" if right_lane_free_for_fsm else "BLOCKED ❌"
        lines += [
            "── LANE STATUS ───────────────────────────────",
            f"  Position : Lane {current_lane} / {total_lanes}   |   Target: {lane_target}",
            f"  Right    : {right_status}   |   Exists: {'YES' if right_exists else 'NO'}",
        ]

        if fail_count > 0:
            lines.append(f"  Fail cnt : {fail_count}/{max_checks}  (re-checks without safe gap)")
        if fallback:
            lines.append("  ⚠️  FALLBACK STOP TRIGGERED in current lane")
        lines.append("")

        # --- Section: Maneuver progress ---
        lines += [
            "── MANEUVER STATUS ───────────────────────────",
            f"  Lane change: {'IN PROGRESS 🔄' if lane_chg_ip else 'NO'}",
            f"  Braking    : {'IN PROGRESS 🛑' if braking_ip else 'NO'}",
            f"  Stopped    : {'YES ✅' if (self.bridge_stopped or self.phase == 'STOPPED_HAZARD') else 'NO'}",
            f"  Hazard lts : {'ON 🔆' if self.hazard_on else 'OFF'}",
            "",
        ]

        # --- Section: Vehicle & Environment ---
        dmin_txt = f"{dmin:.1f} m" if dmin is not None else "--"
        lines += [
            "── ENVIRONMENT ──────────────────────────────",
            f"  Speed    : {self.ego_speed_kmh:.1f} km/h   |   Nearest veh: {dmin_txt}  "
            f"({'OK' if dist_ok else 'CLOSE ⚠️'})",
            f"  Front obs: {'YES ⚠️' if front_obs else 'NO'}   |   Right-side occ: {'YES ⚠️' if right_side_occ else 'NO'}",
            f"  Percept. : {perception_conf*100:.0f}% confidence",
            "",
        ]

        # --- Section: Timeline progress bar ---
        suspect_ic = "✅" if tl.get("suspected")       else ("🔵" if fsm_suspected   else "⬜")
        confirm_ic = "✅" if tl.get("confirmed_alert") else ("🟡" if fsm_confirmed    else "⬜")
        keep_ic    = "✅" if tl.get("keep_lane_slowdown") else "⬜"
        check_ic   = "✅" if tl.get("check_right_lane")   else "⬜"
        chg_ic     = "✅" if tl.get("change_right")        else "⬜"
        brake_ic   = "✅" if tl.get("gradual_brake")       else "⬜"
        stop_ic    = "✅" if tl.get("stopped_hazard")      else "⬜"
        lines += [
            "── SEQUENCE TIMELINE ─────────────────────────",
            f"  {suspect_ic}Suspect → {confirm_ic}Confirm → {keep_ic}KeepLane → "
            f"{check_ic}CheckR → {chg_ic}Change → {brake_ic}Brake → {stop_ic}Stop",
        ]

        if countdown_s is not None and countdown_s > 0.0:
            bar = self._progress_bar(countdown_s, total=self.fsm.alert_seconds or 1.0, width=12)
            lines.append(f"  Takeover in: {int(countdown_s)+1}s  [{bar}]")

        lines += [
            "",
            "── REASON ───────────────────────────────────",
            f"  {why}",
            "",
            "Keys: ↑ fwd  ↓ brake/rev  ←→ steer  Space brake  R reset  M manual",
        ]

        if self.bridge_message:
            lines.append(f"Bridge: {self.bridge_message}")
        if road_result.get("lane_status"):
            lines.append(f"Lane vision: {road_result.get('lane_status')}")

        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Main tick — called every 100 ms
    # ------------------------------------------------------------------

    def update_system(self):
        ret, frame_d = self.cap_driver.read()
        if not ret:
            try:
                self.cap_driver.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ret, frame_d = self.cap_driver.read()
            except Exception:
                pass

        if not ret or frame_d is None:
            return

        self._recv_latest()

        # --- Drowsiness detection ---
        d = self.drowsy.update(frame_d)
        drowsy_score          = d.get("drowsy_score", 0)
        eyes_closed_sec       = d.get("eyes_closed_sec", 0.0)
        both_eyes_closed      = d.get("both_eyes_closed", False)
        left_eye_img          = d.get("left_eye_img")
        right_eye_img         = d.get("right_eye_img")
        left_eye_pts          = d.get("left_eye_pts")
        right_eye_pts         = d.get("right_eye_pts")
        # New detector fields
        det_suspected         = d.get("drowsiness_suspected",  False)
        det_confirmed         = d.get("drowsiness_confirmed",  False)
        det_confidence        = d.get("drowsiness_confidence", 0.0)
        det_reliable          = d.get("detection_reliable",    True)

        base = self.frame_cockpit if self.frame_cockpit is not None else self.frame_road
        if base is None:
            base = self.frame_top

        # --- Road / object detection (skip-frame-optimised) ---
        road_result = self.cached_road_result
        detections  = road_result.get("detections", [])
        right_lane_free = True

        if base is not None and self.road_skip_count % 3 == 0:
            try:
                road_result = self.road.detect(base) or {}
                self.cached_road_result = road_result
                self.last_lane_result   = road_result
                right_lane_free = road_result.get("right_lane_free", True)
                detections      = road_result.get("detections", []) or []
            except Exception as e:
                self.last_lane_result = {}
                detections       = []
                right_lane_free  = True
                print("⚠️ RoadDetector error:", e)
        else:
            right_lane_free = road_result.get("right_lane_free", True)
            detections      = road_result.get("detections", []) or []

        self.road_skip_count += 1
        detections = self.tracker.update(detections)

        # --- Merge right-lane info: bridge (truth) > camera > road detector ---
        right_lane_free_for_fsm = (
            self.bridge_right_lane_free
            if self.bridge_right_lane_free is not None
            else (
                self.cam_right_lane_free_estimate
                if self.cam_right_lane_free_estimate is not None
                else right_lane_free
            )
        )
        right_lane_detected_for_fsm = (
            self.bridge_right_lane_exists
            if self.bridge_right_lane_exists is not None
            else True
        )
        stopped_for_fsm = self.bridge_stopped or (self.phase == "STOPPED_HAZARD")

        # Best perception confidence available
        perception_conf_for_fsm = max(
            self.bridge_perception_confidence,
            self.cam_perception_confidence
        )

        # Obstacle detected: combine camera publisher signals
        obstacle_for_fsm = (
            self.cam_right_side_occupied
            or self.cam_front_obstacle_present
        )

        # --- FSM update ---
        state, info = self.fsm.update(
            drowsy_score=drowsy_score,
            right_lane_free=right_lane_free_for_fsm,
            nearest_vehicle_m=self.nearest_vehicle_m,
            ego_speed_kmh=self.ego_speed_kmh,
            eyes_closed_sec=eyes_closed_sec,
            both_eyes_closed=both_eyes_closed,
            right_lane_detected=right_lane_detected_for_fsm,
            obstacle_detected=obstacle_for_fsm,
            perception_confidence=perception_conf_for_fsm,
            vehicle_stable=True,
            lane_change_done=self.lane_change_done,
            rightmost_lane_reached=False,
            stopped=stopped_for_fsm,
            # Lane-aware
            current_lane=self.current_lane,
            total_lanes=self.total_lanes,
            safe_stop_on_current_lane=True,
            max_right_checks=5,
            # New: pass detector confirmation flags directly
            drowsiness_suspected_flag=det_suspected,
            drowsiness_confirmed_flag=det_confirmed,
            drowsiness_confidence=det_confidence,
            detection_reliable=det_reliable,
        )

        # Consume the one-shot lane-change signal after FSM has processed it
        self.lane_change_done = False

        safety_states = getattr(self.fsm, "SAFETY_STATES", set())

        # ------------------------------------------------------------------
        # Risk label
        # ------------------------------------------------------------------
        risk_value = max(0.0, min(1.0, float(drowsy_score) / 100.0))

        if self.phase in ("STOPPED_HAZARD", "STOPPED"):
            risk_txt   = "TERMINÉ (SÉCURISÉ)"
            risk_value = 0.0
        elif state in safety_states or self.phase in (
            "KEEP_LANE_SLOWDOWN", "CHECK_RIGHT_LANE", "CHANGE_ONE_RIGHT",
            "ALIGN_IN_LANE", "GRADUAL_BRAKE"
        ):
            risk_txt = "CRITICAL"
        elif state == "DROWSINESS_CONFIRMED_ALERT":
            risk_txt = "HIGH"
        elif state == "DROWSINESS_SUSPECTED":
            risk_txt = "MEDIUM"
        elif drowsy_score >= 70:
            risk_txt = "HIGH"
        elif drowsy_score >= 40:
            risk_txt = "MEDIUM"
        else:
            risk_txt = "LOW"

        if hasattr(self.ui, "labelRisk"):
            self.ui.labelRisk.setText(f"Risk: {risk_value:.2f} ({risk_txt})")
            if risk_txt == "TERMINÉ (SÉCURISÉ)":
                self.ui.labelRisk.setStyleSheet("color: #00ff00; font-weight: 900;")
            elif risk_txt == "LOW":
                self.ui.labelRisk.setStyleSheet("color: #4cd964; font-weight: 800;")
            elif risk_txt == "MEDIUM":
                self.ui.labelRisk.setStyleSheet("color: #ffd60a; font-weight: 800;")
            elif risk_txt == "HIGH":
                self.ui.labelRisk.setStyleSheet("color: #ff9f0a; font-weight: 800;")
            else:
                self.ui.labelRisk.setStyleSheet("color: #ff3b30; font-weight: 900;")

        # Alert beep on drowsiness confirmed
        if state == "DROWSINESS_CONFIRMED_ALERT":
            now = time.time()
            if now - self.last_beep_t >= 1.0:
                self.last_beep_t = now
                beep()
                beep()

        # ------------------------------------------------------------------
        # FPS counter
        # ------------------------------------------------------------------
        self.frame_count += 1
        now = time.time()
        if now - self.last_fps_time >= 1.0:
            fps              = self.frame_count / max(0.2, now - self.last_fps_time)
            self.frame_count = 0
            self.last_fps_time = now
            if hasattr(self.ui, "labelFPS"):
                self.ui.labelFPS.setText(f"FPS: {fps:.1f}")

        # ------------------------------------------------------------------
        # Eye images + driver video
        # ------------------------------------------------------------------
        if hasattr(self.ui, "lblEyeLeft") and left_eye_img is not None:
            self._show_frame_in_label(left_eye_img, self.ui.lblEyeLeft)
        if hasattr(self.ui, "lblEyeRight") and right_eye_img is not None:
            self._show_frame_in_label(right_eye_img, self.ui.lblEyeRight)

        if hasattr(self.ui, "lblEyeLeftState"):
            self.ui.lblEyeLeftState.setText(f"Left:  {d.get('state', 'AWAKE')}")
        if hasattr(self.ui, "lblEyeRightState"):
            self.ui.lblEyeRightState.setText(f"Right: {d.get('state', 'AWAKE')}")
        if hasattr(self.ui, "lblDrowsyPercent"):
            self.ui.lblDrowsyPercent.setText(f"Drowsy: {drowsy_score}%  (smooth: {d.get('smoothed_drowsiness_score', 0.0):.1f})")
        if hasattr(self.ui, "lblEyesClosedSec"):
            self.ui.lblEyesClosedSec.setText(f"Eyes closed: {eyes_closed_sec:.1f}s")

        driver_show = frame_d.copy()
        if left_eye_pts is not None:
            le = np.array(left_eye_pts, dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(driver_show, [le], True, (0, 255, 255), 2)
        if right_eye_pts is not None:
            re = np.array(right_eye_pts, dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(driver_show, [re], True, (0, 255, 255), 2)

        if det_confirmed or state == "DROWSINESS_CONFIRMED_ALERT":
            cv2.putText(driver_show, "SOMNOLENCE CONFIRMÉE", (25, 55),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.95, (0, 0, 255), 3)
        elif det_suspected or state == "DROWSINESS_SUSPECTED":
            cv2.putText(driver_show, "SOMNOLENCE SUSPECTÉE", (25, 55),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.95, (0, 165, 255), 3)

        if hasattr(self.ui, "lblDriverVideo"):
            self._show_frame_in_label(driver_show, self.ui.lblDriverVideo)

        # ------------------------------------------------------------------
        # Road video
        # ------------------------------------------------------------------
        road_frame = (self.frame_cockpit if self.frame_cockpit is not None
                      else (self.frame_road if self.frame_road is not None
                            else self.frame_top))

        if hasattr(self.ui, "lblRoadVideo"):
            if road_frame is None:
                self.ui.lblRoadVideo.setText("Waiting CARLA video...")
            else:
                road_show             = self._draw_yolo(road_frame, detections)
                road_show, lane_drawn = self._draw_lane_overlay(road_show, road_result)
                h_fr, w_fr            = road_show.shape[:2]

                dmin = info.get("nearest_vehicle_m", None)

                # --- Top-left HUD: speed / distance ---
                cv2.putText(road_show, f"Speed: {self.ego_speed_kmh:.1f} km/h", (20, 35),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2)
                cv2.putText(road_show,
                            f"Nearest veh: {'--' if dmin is None else f'{dmin:.1f} m'}",
                            (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.80, (255, 255, 255), 2)

                # --- Mode banner (top centre) ---
                is_autopilot = (self.bridge_mode == "AUTOPILOT")
                mode_txt   = "AUTOPILOT" if is_autopilot else "MANUAL"
                mode_col   = (0, 60, 230) if is_autopilot else (0, 190, 0)
                (tw, th), _ = cv2.getTextSize(mode_txt, cv2.FONT_HERSHEY_SIMPLEX, 1.2, 3)
                cx = max(0, w_fr // 2 - tw // 2)
                cv2.putText(road_show, mode_txt, (cx, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.2, mode_col, 3)

                # --- FSM state overlay ---
                cv2.putText(road_show,
                            f"FSM: {state}   Phase: {self.phase}",
                            (20, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.65, mode_col, 2)

                # --- Lane position ---
                rightmost_reached = info.get("rightmost_lane_reached", False)
                lane_suffix = "  [VOIE LA PLUS A DROITE ✓]" if rightmost_reached else \
                              f"  → vers voie {max(1, self.current_lane - 1)}"
                lane_info_txt = f"Voie {self.current_lane} / {self.total_lanes}{lane_suffix}"
                cv2.putText(road_show, lane_info_txt, (20, 138),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.70, (255, 220, 50), 2)

                # --- Lane-change banner (large, centred) ---
                lc_ip  = info.get("lane_change_in_progress", False) or self.bridge_lane_change_in_progress
                brk_ip = info.get("braking_in_progress",     False) or self.bridge_braking_in_progress
                stopped_now = self.bridge_stopped or (self.phase == "STOPPED_HAZARD")

                if stopped_now:
                    # Full-width green banner at vertical centre
                    overlay = road_show.copy()
                    cv2.rectangle(overlay, (0, h_fr // 2 - 55), (w_fr, h_fr // 2 + 55),
                                  (0, 60, 0), -1)
                    cv2.addWeighted(overlay, 0.55, road_show, 0.45, 0, road_show)
                    stop_txt = "ARRET COMPLET  -  SECURISE"
                    (sw, sh), _ = cv2.getTextSize(stop_txt, cv2.FONT_HERSHEY_SIMPLEX, 1.4, 4)
                    sx = max(0, w_fr // 2 - sw // 2)
                    cv2.putText(road_show, stop_txt, (sx, h_fr // 2 + 15),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 255, 80), 4)
                    cv2.putText(road_show, "Feux de detresse actifs",
                                (max(0, w_fr // 2 - 140), h_fr // 2 + 50),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.80, (0, 200, 80), 2)

                elif lc_ip:
                    # Orange lane-change banner
                    overlay = road_show.copy()
                    cv2.rectangle(overlay, (0, h_fr - 120), (w_fr, h_fr - 60),
                                  (0, 80, 160), -1)
                    cv2.addWeighted(overlay, 0.55, road_show, 0.45, 0, road_show)
                    lc_txt = f"CHANGEMENT DE VOIE  {self.current_lane} -> {max(1, self.current_lane-1)}"
                    (lw, lh), _ = cv2.getTextSize(lc_txt, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 3)
                    lx = max(0, w_fr // 2 - lw // 2)
                    cv2.putText(road_show, lc_txt, (lx, h_fr - 75),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 200, 255), 3)

                elif brk_ip:
                    # Red braking banner
                    overlay = road_show.copy()
                    cv2.rectangle(overlay, (0, h_fr - 120), (w_fr, h_fr - 60),
                                  (0, 0, 140), -1)
                    cv2.addWeighted(overlay, 0.55, road_show, 0.45, 0, road_show)
                    spd_bar = int(clamp(self.ego_speed_kmh / 60.0, 0.0, 1.0) * (w_fr - 40))
                    cv2.rectangle(road_show, (20, h_fr - 55), (20 + spd_bar, h_fr - 35),
                                  (0, 80, 255), -1)
                    brk_txt = f"FREINAGE PROGRESSIF   {self.ego_speed_kmh:.1f} km/h -> 0"
                    (bw, bh), _ = cv2.getTextSize(brk_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.90, 2)
                    bx = max(0, w_fr // 2 - bw // 2)
                    cv2.putText(road_show, brk_txt, (bx, h_fr - 75),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.90, (80, 100, 255), 2)

                if not lane_drawn and road_result.get("lane_status"):
                    cv2.putText(road_show, road_result.get("lane_status"), (20, 170),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.60, (180, 180, 0), 2)

                # Bottom help bar (only in MANUAL mode)
                if not is_autopilot:
                    cv2.putText(road_show,
                                "Drive: ↑ avancer | ↓ freiner/reculer | ←→ direction | Espace frein | R reset",
                                (20, h_fr - 18),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.58, (200, 200, 200), 1)

                self._show_frame_in_label(road_show, self.ui.lblRoadVideo)

        # ------------------------------------------------------------------
        # Detected objects list
        # ------------------------------------------------------------------
        if hasattr(self.ui, "lblObjects"):
            if base is None or len(detections) == 0:
                self.ui.lblObjects.setText("Detected Objects:\n- none")
            else:
                fh, fw = base.shape[:2]
                lines_obj = ["Detected Objects (Tracking IDs):"]
                for det in detections[:10]:
                    name     = det["name"]
                    conf     = det["conf"]
                    tid      = det.get("track_id", "-")
                    dist_est = self._estimate_distance_m(det["xyxy"], fw, fh)
                    lines_obj.append(f"- ID {tid} | {name:12s} {conf*100:>3.0f}% ~{dist_est:>5.1f} m")
                self.ui.lblObjects.setText("\n".join(lines_obj))

        # ------------------------------------------------------------------
        # Control mode label
        # ------------------------------------------------------------------
        if hasattr(self.ui, "labelControlMode"):
            ctrl_mode = info.get("control_mode", "MANUAL")
            if ctrl_mode == "AUTOPILOT" or self.bridge_mode == "AUTOPILOT":
                self.ui.labelControlMode.setText("🤖 Mode: AUTOPILOTE")
                self.ui.labelControlMode.setStyleSheet("color: #ff3b30; font-weight: 900;")
            else:
                self.ui.labelControlMode.setText("👤 Mode: MANUEL")
                self.ui.labelControlMode.setStyleSheet("color: #4cd964; font-weight: 800;")

        # ------------------------------------------------------------------
        # ADAS safety monitor panel (labelDecisionTitle)
        # ------------------------------------------------------------------
        if hasattr(self.ui, "labelDecisionTitle"):
            panel_text = self._build_adas_panel(
                state, info, d, right_lane_free_for_fsm,
                eyes_closed_sec, both_eyes_closed, road_result
            )
            self.ui.labelDecisionTitle.setText(panel_text)

        # ------------------------------------------------------------------
        # Command dispatch
        # ------------------------------------------------------------------
        try:
            # In MANUAL mode: send keyboard control every tick AND on key events
            if self.bridge_mode != "AUTOPILOT":
                self.send_manual_control()

            # Trigger AUTOPILOT as soon as drowsiness is confirmed (at 5 s).
            takeover_now = (
                state in safety_states
                or state == "DROWSINESS_CONFIRMED_ALERT"
                or info.get("control_mode") == "AUTOPILOT"
            )
            if takeover_now and not self.brake_sent:
                self.send_cmd("BRAKE", drowsiness_confirmed=det_confirmed)
                self.brake_sent = True
                print("🛑 Drowsiness confirmed — switching to AUTOPILOT")

            # Reset brake_sent when fully back to normal MANUAL driving
            elif state == "NORMAL" and self.bridge_mode == "MANUAL":
                self.brake_sent = False
        except Exception:
            pass


if __name__ == "__main__":
    try:
        from PySide6.QtWidgets import QApplication

        app = QApplication(sys.argv)
        w   = MainWindow()
        sys.exit(app.exec())
    except Exception as e:
        print("💥 UI crash:", e)
        sys.exit(1)
