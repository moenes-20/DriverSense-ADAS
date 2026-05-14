import os
import sys
import cv2
import torch
import numpy as np
from ultralytics import YOLO

YOLO_PATH = r"C:\Users\MSI\Desktop\TA1\pfa\projet drive\dataset_yolo_bdd\runs\detect\train\weights\best.pt"
CLRNET_REPO = r"C:\Users\MSI\Desktop\TA1\pfa\projet drive\dataset_yolo_bdd\bdd100k_lane_demo\CLRNet"
CLRNET_CFG = r"C:\Users\MSI\Desktop\TA1\pfa\projet drive\dataset_yolo_bdd\bdd100k_lane_demo\CLRNet\configs\clrnet\clr_resnet18_culane.py"
CLRNET_CKPT = r"C:\Users\MSI\Desktop\TA1\pfa\projet drive\projet_finale\road\culane_r18.pth"


class CLRNetLaneDetector:
    def __init__(self):
        self.ready = False
        self.last_error = ""
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.cfg = None
        self.model = None
        self.lane_model_name = "CLRNet culane_r18.pth"
        self._try_init()

    def _try_init(self):
        try:
            if not os.path.isdir(CLRNET_REPO):
                raise FileNotFoundError(f"CLRNet repo introuvable: {CLRNET_REPO}")
            if not os.path.isfile(CLRNET_CFG):
                raise FileNotFoundError(f"Config CLRNet introuvable: {CLRNET_CFG}")
            if not os.path.isfile(CLRNET_CKPT):
                raise FileNotFoundError(f"Checkpoint CLRNet introuvable: {CLRNET_CKPT}")
            if CLRNET_REPO not in sys.path:
                sys.path.insert(0, CLRNET_REPO)
            from clrnet.utils.config import Config
            from clrnet.models.registry import build_net
            self.cfg = Config.fromfile(CLRNET_CFG)
            self.model = build_net(self.cfg)
            ckpt = torch.load(CLRNET_CKPT, map_location="cpu")
            state_dict = ckpt.get("net", ckpt)
            clean_state = {}
            for k, v in state_dict.items():
                clean_state[k[7:] if k.startswith("module.") else k] = v
            self.model.load_state_dict(clean_state, strict=False)
            self.model.to(self.device)
            self.model.eval()
            self.ready = True
            self.last_error = ""
            print(f"✅ CLRNet chargé sur {self.device}")
        except Exception as e:
            self.ready = False
            self.last_error = str(e)
            print("⚠️ CLRNet init failed:", e)

    def _get_norm(self):
        mean = np.array([103.939, 116.779, 123.68], dtype=np.float32)
        std = np.array([1.0, 1.0, 1.0], dtype=np.float32)
        try:
            img_norm = getattr(self.cfg, "img_norm", None)
            if img_norm is not None:
                if hasattr(img_norm, "mean"):
                    mean = np.array(list(img_norm.mean), dtype=np.float32)
                    std = np.array(list(img_norm.std), dtype=np.float32)
                elif isinstance(img_norm, dict):
                    mean = np.array(img_norm.get("mean", mean.tolist()), dtype=np.float32)
                    std = np.array(img_norm.get("std", std.tolist()), dtype=np.float32)
        except Exception:
            pass
        std = np.where(std == 0, 1.0, std)
        return mean, std

    def _prepare_tensor(self, frame):
        ori_w = int(getattr(self.cfg, "ori_img_w", 1640))
        ori_h = int(getattr(self.cfg, "ori_img_h", 590))
        img_w = int(getattr(self.cfg, "img_w", 800))
        img_h = int(getattr(self.cfg, "img_h", 320))
        cut_height = int(getattr(self.cfg, "cut_height", 270))
        resized = cv2.resize(frame, (ori_w, ori_h), interpolation=cv2.INTER_LINEAR)
        cut_height = max(0, min(cut_height, ori_h - 1))
        cropped = resized[cut_height:, :, :]
        if cropped.size == 0:
            cropped = resized.copy()
        proc = cv2.resize(cropped, (img_w, img_h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        mean, std = self._get_norm()
        proc = (proc - mean.reshape(1, 1, 3)) / std.reshape(1, 1, 3)
        return torch.from_numpy(proc.transpose(2, 0, 1)).float().unsqueeze(0).to(self.device)

    def _enhance_for_lanes(self, frame):
        img = cv2.convertScaleAbs(frame, alpha=1.10, beta=8)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        h, s, v = cv2.split(hsv)
        v = cv2.equalizeHist(v)
        hsv = cv2.merge([h, s, v])
        return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    def _lane_points_from_obj(self, lane):
        pts = None
        try:
            if hasattr(lane, "to_array"):
                pts = lane.to_array(self.cfg)
            elif hasattr(lane, "points"):
                pts = lane.points
        except Exception:
            pts = getattr(lane, "points", None)
        if pts is None:
            return None
        pts = np.array(pts, dtype=np.float32)
        if pts.ndim != 2 or pts.shape[0] < 2:
            return None
        pts = pts[np.isfinite(pts).all(axis=1)]
        return pts if pts.shape[0] >= 2 else None

    def _map_pts_to_frame(self, pts, out_shape):
        h, w = out_shape[:2]
        ori_w = float(getattr(self.cfg, "ori_img_w", 1640))
        ori_h = float(getattr(self.cfg, "ori_img_h", 590))
        pts = pts.copy()
        valid = (
            (pts[:, 0] > -0.25 * ori_w) & (pts[:, 0] < 1.25 * ori_w) &
            (pts[:, 1] > -0.10 * ori_h) & (pts[:, 1] < 1.10 * ori_h)
        )
        pts = pts[valid]
        if pts.shape[0] < 2:
            return None
        pts[:, 0] = pts[:, 0] * (w / ori_w)
        pts[:, 1] = pts[:, 1] * (h / ori_h)
        return pts

    def _smooth_lane(self, pts, h, w):
        pts = pts[np.argsort(pts[:, 1])]
        if pts.shape[0] < 4:
            return None
        y = pts[:, 1]
        x = pts[:, 0]
        try:
            coef = np.polyfit(y, x, deg=2 if len(pts) >= 6 else 1)
            y_new = np.linspace(float(y.min()), float(y.max()), 16)
            x_new = np.polyval(coef, y_new)
            sm = np.stack([x_new, y_new], axis=1).astype(np.float32)
        except Exception:
            sm = pts
        sm[:, 0] = np.clip(sm[:, 0], 0, w - 1)
        sm[:, 1] = np.clip(sm[:, 1], 0, h - 1)
        return sm

    def _lane_is_plausible(self, pts, h, w):
        if pts is None or pts.shape[0] < 4:
            return False
        y = pts[:, 1]
        x = pts[:, 0]
        if float(y.max() - y.min()) < 0.16 * h:
            return False
        if float(y.max()) < 0.62 * h:
            return False
        bx = float(x[np.argmax(y)])
        tx = float(x[np.argmin(y)])
        if bx < 0.08 * w or bx > 0.92 * w:
            return False
        if abs(bx - tx) > 0.45 * w:
            return False
        return True

    def _postprocess_lanes(self, raw_lanes, out_shape):
        h, w = out_shape[:2]
        candidates = []
        for lane in raw_lanes:
            raw_pts = self._lane_points_from_obj(lane)
            if raw_pts is None:
                continue
            pts = self._map_pts_to_frame(raw_pts, out_shape)
            if pts is None:
                continue
            pts = self._smooth_lane(pts, h, w)
            if not self._lane_is_plausible(pts, h, w):
                continue
            bx = float(pts[np.argmax(pts[:, 1]), 0])
            side = "left" if bx < (w * 0.5) else "right"
            score = abs(bx - (w * 0.5))
            candidates.append({"points": pts, "bottom_x": bx, "side": side, "score": score})
        left = sorted([c for c in candidates if c["side"] == "left"], key=lambda c: c["score"])
        right = sorted([c for c in candidates if c["side"] == "right"], key=lambda c: c["score"])
        selected = []
        if left:
            selected.append(left[0]["points"])
        if right:
            selected.append(right[0]["points"])
        return selected

    def _build_generic_guides(self, frame_shape):
        h, w = frame_shape[:2]
        y_top = int(0.63 * h)
        y_mid = int(0.80 * h)
        y_bot = h - 1
        cx = int(0.52 * w)
        left = np.array([[int(0.43 * w), y_bot], [int(0.40 * w), y_mid], [cx - int(0.06 * w), y_top]], dtype=np.int32)
        right = np.array([[int(0.62 * w), y_bot], [int(0.60 * w), y_mid], [cx + int(0.04 * w), y_top]], dtype=np.int32)
        return [left.tolist(), right.tolist()]

    def _hough_guides(self, frame):
        h, w = frame.shape[:2]
        roi = frame[int(0.55*h):, :]
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(gray, 80, 170)
        lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=35, minLineLength=30, maxLineGap=40)
        left_pts, right_pts = [], []
        if lines is not None:
            for l in lines[:, 0, :]:
                x1, y1, x2, y2 = map(int, l)
                dx = x2 - x1
                dy = y2 - y1
                if abs(dx) < 8:
                    continue
                slope = dy / float(dx)
                if abs(slope) < 0.25:
                    continue
                x1g, y1g = x1, y1 + int(0.55*h)
                x2g, y2g = x2, y2 + int(0.55*h)
                if slope < 0 and max(x1g, x2g) < 0.65 * w:
                    left_pts += [(x1g, y1g), (x2g, y2g)]
                elif slope > 0 and min(x1g, x2g) > 0.35 * w:
                    right_pts += [(x1g, y1g), (x2g, y2g)]
        out = []
        for pts in (left_pts, right_pts):
            if len(pts) < 4:
                continue
            pts = np.array(pts, dtype=np.float32)
            yy = pts[:, 1]
            xx = pts[:, 0]
            try:
                coef = np.polyfit(yy, xx, deg=1)
                y_top = int(0.62*h)
                y_bot = h - 1
                y_mid = int(0.80*h)
                poly = np.array([[np.polyval(coef, y_bot), y_bot], [np.polyval(coef, y_mid), y_mid], [np.polyval(coef, y_top), y_top]], dtype=np.int32)
                poly[:, 0] = np.clip(poly[:, 0], 0, w - 1)
                out.append(poly.tolist())
            except Exception:
                pass
        return out

    def _lanes_to_overlay(self, polylines, out_shape, fallback=False):
        h, w = out_shape[:2]
        overlay = np.zeros((h, w, 3), dtype=np.uint8)
        out_lines = []
        color = (255, 255, 0) if not fallback else (0, 220, 255)
        thickness = 5 if not fallback else 4
        for pts in polylines:
            pts_int = np.array(pts, dtype=np.int32)
            if pts_int.shape[0] >= 2:
                cv2.polylines(overlay, [pts_int.reshape((-1, 1, 2))], False, color, thickness)
                out_lines.append(pts_int.tolist())
        return overlay, out_lines

    def _infer_once(self, frame):
        x = self._prepare_tensor(frame)
        with torch.no_grad():
            output = self.model(x)
            try:
                lanes_batch = self.model.get_lanes(output)
            except Exception:
                lanes_batch = self.model.heads.get_lanes(output)
        raw_lanes = lanes_batch[0] if isinstance(lanes_batch, (list, tuple)) and len(lanes_batch) > 0 else []
        filtered = self._postprocess_lanes(raw_lanes, frame.shape)
        overlay, polylines = self._lanes_to_overlay(filtered, frame.shape, fallback=False)
        return overlay, polylines, len(raw_lanes)

    def infer(self, frame):
        if not self.ready:
            guides = self._build_generic_guides(frame.shape)
            overlay, polylines = self._lanes_to_overlay(guides, frame.shape, fallback=True)
            return {"lane_overlay": overlay, "lanes": polylines, "lane_model": self.lane_model_name, "lane_status": f"Fallback guide (CLRNet non prêt: {self.last_error})"}
        try:
            overlay, polylines, raw_count = self._infer_once(frame)
            if polylines:
                return {"lane_overlay": overlay, "lanes": polylines, "lane_model": self.lane_model_name, "lane_status": f"CLRNet OK ({len(polylines)} lane(s) fiables sur {raw_count})"}
            enhanced = self._enhance_for_lanes(frame)
            overlay2, polylines2, raw_count2 = self._infer_once(enhanced)
            if polylines2:
                return {"lane_overlay": overlay2, "lanes": polylines2, "lane_model": self.lane_model_name, "lane_status": f"CLRNet OK après enhancement ({len(polylines2)} lane(s) fiables sur {raw_count2})"}
            guides = self._hough_guides(frame)
            if len(guides) < 2:
                guides = self._build_generic_guides(frame.shape)
            overlay3, polylines3 = self._lanes_to_overlay(guides, frame.shape, fallback=True)
            return {"lane_overlay": overlay3, "lanes": polylines3, "lane_model": self.lane_model_name, "lane_status": "Fallback guide affiché (CLRNet non fiable sur cette frame)"}
        except Exception as e:
            self.last_error = str(e)
            guides = self._build_generic_guides(frame.shape)
            overlay, polylines = self._lanes_to_overlay(guides, frame.shape, fallback=True)
            return {"lane_overlay": overlay, "lanes": polylines, "lane_model": self.lane_model_name, "lane_status": f"Fallback guide (CLRNet erreur: {e})"}


class RoadDetector:
    def __init__(self):
        self.model = YOLO(YOLO_PATH)
        self.blocking_classes = [0, 1, 2, 3]
        self.clrnet = CLRNetLaneDetector()

    def detect(self, frame):
        results = self.model(frame, conf=0.4, verbose=False)[0]
        h, w = frame.shape[:2]
        detections = []
        right_lane_free = True
        for box in results.boxes:
            cls_id = int(box.cls)
            conf = float(box.conf)
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            x1, y1, x2, y2 = float(x1), float(y1), float(x2), float(y2)
            name = results.names.get(cls_id, str(cls_id))
            cx = (x1 + x2) / 2.0
            in_right_zone = cx > (0.60 * w)
            if cls_id in self.blocking_classes and in_right_zone:
                right_lane_free = False
            detections.append({"cls_id": cls_id, "name": name, "conf": conf, "xyxy": [x1, y1, x2, y2], "in_right_zone": bool(in_right_zone)})
        lane_result = self.clrnet.infer(frame)
        return {
            "right_lane_free": right_lane_free,
            "detections": detections,
            "lane_overlay": lane_result.get("lane_overlay"),
            "lanes": lane_result.get("lanes", []),
            "lane_model": lane_result.get("lane_model", "CLRNet"),
            "lane_status": lane_result.get("lane_status", ""),
        }
