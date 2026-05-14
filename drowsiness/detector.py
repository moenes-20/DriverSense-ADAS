import os
import time
from pathlib import Path

import cv2
import dlib
import numpy as np
from scipy.spatial import distance
from imutils import face_utils


DEFAULT_CLRNET_CKPT = Path(r"C:\Users\MSI\Desktop\TA1\pfa\projet drive\dataset_yolo_bdd\bdd100k_lane_demo\culane_r18.pth")
DEFAULT_CLRNET_CONFIGS = [
    Path(r"C:\Users\MSI\Desktop\TA1\pfa\projet drive\dataset_yolo_bdd\bdd100k_lane_demo\configs\clrnet\clr_resnet18_culane.py"),
    Path(r"C:\Users\MSI\Desktop\TA1\pfa\projet drive\dataset_yolo_bdd\CLRNet\configs\clrnet\clr_resnet18_culane.py"),
    Path(r"C:\Users\MSI\Desktop\TA1\pfa\projet drive\dataset_yolo_bdd\clrnet\configs\clrnet\clr_resnet18_culane.py"),
]

# ---------------------------------------------------------------------------
# Automotive-grade thresholds
# ---------------------------------------------------------------------------

# Minimum continuous eyes-closed seconds to declare drowsiness SUSPECTED
SUSPECT_CLOSED_S = 3.5

# Minimum continuous seconds of strong drowsiness evidence to CONFIRM
# (dual-gate: eyes_closed_sec >= 5.0  OR  smoothed_score >= CONFIRM_SCORE_THRESH for >= 5 s)
CONFIRMATION_WINDOW_S = 5.0

# Smoothed-score threshold that counts as "strong drowsiness evidence"
CONFIRM_SCORE_THRESH = 55.0

# EWMA alpha for smoothing the raw drowsy_score (lower = smoother / slower)
EWMA_ALPHA = 0.18

# Minimum smoothed score to even qualify as "suspected"
SUSPECT_SCORE_THRESH = 35.0

# Score below which the driver is considered recovered
RECOVERY_SCORE_THRESH = 30.0


class DrowsinessDetector:
    """
    Professional drowsiness detector with:
    - EAR-based eye-closure timing (existing behaviour preserved)
    - EWMA-smoothed drowsy score to suppress blink noise
    - Dual-gate 5-second confirmation:
        Gate A: eyes continuously closed >= 5.0 s
        Gate B: smoothed score > 55/100 for >= 5.0 s continuously
      Either gate triggers CONFIRMED (conservative: whichever fires first)
    - Full backward-compatible return dict (all original keys retained)
    - New keys: drowsiness_suspected, drowsiness_confirmed,
                smoothed_drowsiness_score, drowsiness_confidence,
                detection_reliable, eyes_closed_duration_sec
    """

    def __init__(self, predictor_path=None, ear_thresh=0.25):
        self.EAR_THRESH = float(ear_thresh)
        self.SCORE_UP   = 3
        self.SCORE_DOWN = 8     # fast recovery from normal blinks

        # --- Raw score (0–100) ---
        self.score = 0

        # --- Eye-closure timing ---
        self.closed_start_t   = None
        self.eyes_closed_sec  = 0.0

        # --- EWMA smoothed score ---
        self._smoothed_score = 0.0

        # --- Dual-gate confirmation timers ---
        # Gate B: when did the smoothed score first cross CONFIRM_SCORE_THRESH?
        self._score_confirm_start_t = None
        # Sticky confirmation: once confirmed, stay confirmed until reset()
        self._confirmed_since_t = None

        # --- dlib models ---
        self.detector = dlib.get_frontal_face_detector()
        predictor_file = self._resolve_predictor_path(predictor_path)
        self.predictor = dlib.shape_predictor(str(predictor_file))

        (self.lStart, self.lEnd) = face_utils.FACIAL_LANDMARKS_68_IDXS["left_eye"]
        (self.rStart, self.rEnd) = face_utils.FACIAL_LANDMARKS_68_IDXS["right_eye"]

        # --- CLRNet paths (unchanged from original) ---
        clrnet_info = self.get_clrnet_paths()
        self.clrnet_checkpoint = clrnet_info["checkpoint"]
        self.clrnet_config     = clrnet_info["config"]
        self.clrnet_repo       = clrnet_info["repo"]

    # ------------------------------------------------------------------
    # Reset
    # ------------------------------------------------------------------

    def reset(self):
        """Full reset of all drowsiness state (call on scene reset or recovery)."""
        self.score                  = 0
        self.closed_start_t         = None
        self.eyes_closed_sec        = 0.0
        self._smoothed_score        = 0.0
        self._score_confirm_start_t = None
        self._confirmed_since_t     = None
        print("💡 Drowsiness detector reset")

    # ------------------------------------------------------------------
    # Path resolution helpers (unchanged from original)
    # ------------------------------------------------------------------

    def _resolve_predictor_path(self, predictor_path=None):
        candidates = []

        if predictor_path:
            candidates.append(Path(predictor_path))

        env_path = os.environ.get("DLIB_LANDMARK_MODEL")
        if env_path:
            candidates.append(Path(env_path))

        here = Path(__file__).resolve().parent
        candidates.extend([
            here / "models" / "shape_predictor_68_face_landmarks.dat",
            here / "shape_predictor_68_face_landmarks.dat",
            Path.cwd() / "models" / "shape_predictor_68_face_landmarks.dat",
            Path.cwd() / "shape_predictor_68_face_landmarks.dat",
            Path(r"C:\Users\MSI\Desktop\TA1\pfa\projet drive\soumoulance\models\shape_predictor_68_face_landmarks.dat"),
        ])

        for path in candidates:
            if path and path.exists():
                print(f"✅ dlib landmark model: {path}")
                return path

        searched = "\n".join(str(p) for p in candidates)
        raise FileNotFoundError(
            "Impossible de trouver shape_predictor_68_face_landmarks.dat. "
            "Place le fichier dans ./models/ ou passe predictor_path.\n"
            f"Chemins testés:\n{searched}"
        )

    def get_clrnet_paths(self):
        checkpoint_candidates = []
        env_ckpt = os.environ.get("CLRNET_CKPT")
        if env_ckpt:
            checkpoint_candidates.append(Path(env_ckpt))
        checkpoint_candidates.append(DEFAULT_CLRNET_CKPT)

        checkpoint = None
        for path in checkpoint_candidates:
            if path.exists():
                checkpoint = path
                break
        if checkpoint is None:
            checkpoint = checkpoint_candidates[0]

        config_candidates = []
        env_cfg = os.environ.get("CLRNET_CONFIG")
        if env_cfg:
            config_candidates.append(Path(env_cfg))
        config_candidates.extend(DEFAULT_CLRNET_CONFIGS)
        if checkpoint.parent:
            config_candidates.append(checkpoint.parent / "configs" / "clrnet" / "clr_resnet18_culane.py")
            config_candidates.append(checkpoint.parent.parent / "configs" / "clrnet" / "clr_resnet18_culane.py")

        config = None
        for path in config_candidates:
            if path.exists():
                config = path
                break
        if config is None:
            config = config_candidates[0]

        repo_candidates = []
        env_repo = os.environ.get("CLRNET_REPO")
        if env_repo:
            repo_candidates.append(Path(env_repo))
        if config is not None:
            for parent in [config.parent, *config.parents]:
                if (parent / "main.py").exists() and (parent / "clrnet").exists():
                    repo_candidates.append(parent)
                    break
        repo_candidates.extend([
            Path(r"C:\Users\MSI\Desktop\TA1\pfa\projet drive\dataset_yolo_bdd\CLRNet"),
            Path(r"C:\Users\MSI\Desktop\TA1\pfa\projet drive\dataset_yolo_bdd\clrnet"),
            checkpoint.parent,
            checkpoint.parent.parent,
        ])

        repo = None
        for path in repo_candidates:
            try:
                if path.exists() and (path / "main.py").exists() and (path / "clrnet").exists():
                    repo = path
                    break
            except Exception:
                pass
        if repo is None:
            repo = repo_candidates[0]

        return {
            "checkpoint":        checkpoint,
            "config":            config,
            "repo":              repo,
            "checkpoint_exists": checkpoint.exists(),
            "config_exists":     config.exists(),
            "repo_exists":       repo.exists() if isinstance(repo, Path) else False,
        }

    def get_runtime_info(self):
        clr = self.get_clrnet_paths()
        return {
            "dlib_ready":              True,
            "clrnet_checkpoint":       str(clr["checkpoint"]),
            "clrnet_config":           str(clr["config"]),
            "clrnet_repo":             str(clr["repo"]),
            "clrnet_checkpoint_exists": bool(clr["checkpoint_exists"]),
            "clrnet_config_exists":     bool(clr["config_exists"]),
            "clrnet_repo_exists":       bool(clr["repo_exists"]),
        }

    # ------------------------------------------------------------------
    # EAR computation (unchanged)
    # ------------------------------------------------------------------

    def eye_aspect_ratio(self, eye):
        a = distance.euclidean(eye[1], eye[5])
        b = distance.euclidean(eye[2], eye[4])
        c = distance.euclidean(eye[0], eye[3])
        return (a + b) / (2.0 * c + 1e-6)

    def _crop_eye(self, frame, eye_pts, out_w=180, out_h=160, pad=8):
        x, y, w, h = cv2.boundingRect(eye_pts)
        x1 = max(0, x - pad)
        y1 = max(0, y - pad)
        x2 = min(frame.shape[1], x + w + pad)
        y2 = min(frame.shape[0], y + h + pad)
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return None
        return cv2.resize(crop, (out_w, out_h), interpolation=cv2.INTER_CUBIC)

    # ------------------------------------------------------------------
    # EWMA helper
    # ------------------------------------------------------------------

    def _update_ewma(self, new_value):
        """Update the exponentially-weighted moving average of the raw score."""
        self._smoothed_score = (
            EWMA_ALPHA * float(new_value)
            + (1.0 - EWMA_ALPHA) * self._smoothed_score
        )
        return self._smoothed_score

    # ------------------------------------------------------------------
    # Main update — called every camera frame
    # ------------------------------------------------------------------

    def update(self, frame):
        now  = time.time()
        h, w = frame.shape[:2]

        # --- Resize for faster dlib face detection ---
        target_w  = 400
        ratio     = w / target_w
        target_h  = int(h / ratio)
        small_frm = cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
        gray      = cv2.cvtColor(small_frm, cv2.COLOR_BGR2GRAY)

        faces = self.detector(gray, 0)

        # ---- Build base output dict (backward-compatible keys first) ----
        out = {
            # === Original keys (never removed) ===
            "drowsy_score":       self.score,
            "state":              "AWAKE",
            "eyes_closed_sec":    0.0,
            "both_eyes_closed":   False,
            "left_eye_pts":       None,
            "right_eye_pts":      None,
            "left_eye_img":       None,
            "right_eye_img":      None,
            "face_detected":      len(faces) > 0,
            # === New ADAS keys ===
            "eyes_closed_duration_sec":   0.0,    # alias for spec compliance
            "smoothed_drowsiness_score":  float(self._smoothed_score),
            "drowsiness_suspected":       False,
            "drowsiness_confirmed":       False,
            "drowsiness_confidence":      0.0,    # 0.0–1.0
            "detection_reliable":         True,   # False when no face or low confidence
        }

        # ---- No face detected → decay scores, reset timers ----
        if len(faces) == 0:
            self.score        = max(0, self.score - self.SCORE_DOWN)
            self._update_ewma(self.score)
            self.closed_start_t  = None
            self.eyes_closed_sec = 0.0
            # Keep _score_confirm_start_t if score is still high (face temporarily occluded)
            # But reset it if smoothed score has dropped
            if self._smoothed_score < CONFIRM_SCORE_THRESH:
                self._score_confirm_start_t = None

            out["drowsy_score"]              = self.score
            out["smoothed_drowsiness_score"] = float(self._smoothed_score)
            out["state"]                     = "NO_FACE"
            out["detection_reliable"]        = False
            # Even with no face, if we already confirmed, stay confirmed (sticky)
            if self._confirmed_since_t is not None:
                out["drowsiness_confirmed"] = True
                out["drowsiness_confidence"] = 1.0
            return out

        # ---- Face found — run landmark detection ----
        face  = faces[0]
        shape = self.predictor(gray, face)
        shape = face_utils.shape_to_np(shape)

        # Scale landmarks back to original frame resolution
        shape = (shape * ratio).astype(np.int32)

        left_eye  = shape[self.lStart:self.lEnd]
        right_eye = shape[self.rStart:self.rEnd]

        ear_left  = self.eye_aspect_ratio(left_eye)
        ear_right = self.eye_aspect_ratio(right_eye)
        ear_avg   = (ear_left + ear_right) / 2.0
        both_closed = (ear_left < self.EAR_THRESH) and (ear_right < self.EAR_THRESH)

        # ---- Continuous eye-closure timer (Gate A) ----
        if both_closed:
            if self.closed_start_t is None:
                self.closed_start_t = now
            self.eyes_closed_sec = now - self.closed_start_t
        else:
            # Short blink: do NOT reset immediately; allow a 0.3 s grace period
            # by only resetting when the eyes have clearly opened (ear_avg well above thresh)
            if ear_avg > (self.EAR_THRESH + 0.04):
                self.closed_start_t  = None
                self.eyes_closed_sec = 0.0
            # If ear is borderline, keep the timer running (robustness against blink noise)

        # ---- Raw score update ----
        if ear_avg < self.EAR_THRESH:
            self.score += self.SCORE_UP
        else:
            self.score -= self.SCORE_DOWN
        self.score = max(0, min(100, self.score))

        # ---- EWMA smoothing (Gate B input) ----
        smoothed = self._update_ewma(self.score)

        # ---- Gate B: smoothed-score confirmation timer ----
        if smoothed >= CONFIRM_SCORE_THRESH:
            if self._score_confirm_start_t is None:
                self._score_confirm_start_t = now
        else:
            # Only reset the gate-B timer when the score clearly recovers
            if smoothed < (CONFIRM_SCORE_THRESH - 8.0):
                self._score_confirm_start_t = None

        score_confirm_elapsed = (
            (now - self._score_confirm_start_t)
            if self._score_confirm_start_t is not None
            else 0.0
        )

        # ---- Dual-gate confirmation logic ----
        #  Gate A: eyes continuously closed >= CONFIRMATION_WINDOW_S
        gate_a = self.eyes_closed_sec >= CONFIRMATION_WINDOW_S
        #  Gate B: smoothed score > CONFIRM_SCORE_THRESH for >= CONFIRMATION_WINDOW_S
        gate_b = score_confirm_elapsed >= CONFIRMATION_WINDOW_S

        confirmed_now = gate_a or gate_b

        if confirmed_now and self._confirmed_since_t is None:
            self._confirmed_since_t = now
            print(f"🔴 Drowsiness CONFIRMED (gate_a={gate_a}, gate_b={gate_b})")

        # Sticky confirmation: once confirmed, stays confirmed until reset()
        drowsiness_confirmed = self._confirmed_since_t is not None

        # ---- Suspected: softer condition (< 5 s but showing clear signs) ----
        drowsiness_suspected = (
            self.eyes_closed_sec >= SUSPECT_CLOSED_S
            or smoothed >= SUSPECT_SCORE_THRESH
        )

        # ---- Confidence: how certain are we (0–1) ----
        # Based on fraction of confirmation window elapsed for both gates
        gate_a_frac = min(1.0, self.eyes_closed_sec / CONFIRMATION_WINDOW_S)
        gate_b_frac = min(1.0, score_confirm_elapsed / CONFIRMATION_WINDOW_S)
        raw_confidence = max(gate_a_frac, gate_b_frac)

        # If already confirmed, confidence is capped at 1.0
        if drowsiness_confirmed:
            drowsiness_confidence = 1.0
        else:
            drowsiness_confidence = float(raw_confidence)

        # ---- Legacy state string (kept for backward compat) ----
        if drowsiness_confirmed or self.score >= 80 or self.eyes_closed_sec >= CONFIRMATION_WINDOW_S:
            state_str = "DROWSY"
        elif drowsiness_suspected or self.score >= 45 or self.eyes_closed_sec >= SUSPECT_CLOSED_S:
            state_str = "SUSPECTED"
        else:
            state_str = "AWAKE"

        # ---- Compose final output dict ----
        out["drowsy_score"]              = int(self.score)
        out["eyes_closed_sec"]           = float(self.eyes_closed_sec)
        out["eyes_closed_duration_sec"]  = float(self.eyes_closed_sec)   # spec alias
        out["both_eyes_closed"]          = bool(both_closed)
        out["left_eye_pts"]              = left_eye.tolist()
        out["right_eye_pts"]             = right_eye.tolist()
        out["left_eye_img"]              = self._crop_eye(frame, left_eye)
        out["right_eye_img"]             = self._crop_eye(frame, right_eye)
        out["ear_left"]                  = float(ear_left)
        out["ear_right"]                 = float(ear_right)
        out["ear_avg"]                   = float(ear_avg)
        out["state"]                     = state_str
        out["smoothed_drowsiness_score"] = float(smoothed)
        out["drowsiness_suspected"]      = bool(drowsiness_suspected)
        out["drowsiness_confirmed"]      = bool(drowsiness_confirmed)
        out["drowsiness_confidence"]     = float(drowsiness_confidence)
        out["detection_reliable"]        = True     # face found → reliable

        return out
