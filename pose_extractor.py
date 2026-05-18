"""
Pose Extractor Module
=====================
Uses MoveNet Lightning (TFLite) to detect body landmarks from video frames.
Processes videos frame-by-frame using OpenCV and extracts (x, y)
coordinates of key joints: shoulders, elbows, wrists, hips, knees, ankles.

MoveNet outputs 17 keypoints in COCO order. Raw tensor shape: [1, 1, 17, 3]
where each keypoint is [y, x, confidence_score] (all normalized 0-1).
"""

import os
import bisect

import cv2
import numpy as np

from angle_calculator import calculate_angle

# ---------------------------------------------------------------------------
# TFLite runtime import — prefer the lightweight tflite_runtime package,
# fall back to the full tensorflow bundle if that's what's installed.
# ---------------------------------------------------------------------------
try:
    from tflite_runtime.interpreter import Interpreter as TFLiteInterpreter
except ImportError:
    from tensorflow.lite.python.interpreter import Interpreter as TFLiteInterpreter


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "movenet_lightning.tflite")
MIN_KEYPOINT_SCORE = 0.3


# ---------------------------------------------------------------------------
# MoveNet Lightning — COCO-17 keypoint indices
# ---------------------------------------------------------------------------
MOVENET_KEYPOINTS = {
    "nose":            0,
    "left_eye":        1,
    "right_eye":       2,
    "left_ear":        3,
    "right_ear":       4,
    "left_shoulder":   5,
    "right_shoulder":  6,
    "left_elbow":      7,
    "right_elbow":     8,
    "left_wrist":      9,
    "right_wrist":     10,
    "left_hip":        11,
    "right_hip":       12,
    "left_knee":       13,
    "right_knee":      14,
    "left_ankle":      15,
    "right_ankle":     16,
}

# Total number of keypoints produced by MoveNet
NUM_KEYPOINTS = 17


# Key landmark indices used by the dance comparison pipeline.
KEY_LANDMARKS = {
    "left_shoulder":  MOVENET_KEYPOINTS["left_shoulder"],
    "right_shoulder": MOVENET_KEYPOINTS["right_shoulder"],
    "left_elbow":     MOVENET_KEYPOINTS["left_elbow"],
    "right_elbow":    MOVENET_KEYPOINTS["right_elbow"],
    "left_wrist":     MOVENET_KEYPOINTS["left_wrist"],
    "right_wrist":    MOVENET_KEYPOINTS["right_wrist"],
    "left_hip":       MOVENET_KEYPOINTS["left_hip"],
    "right_hip":      MOVENET_KEYPOINTS["right_hip"],
    "left_knee":      MOVENET_KEYPOINTS["left_knee"],
    "right_knee":     MOVENET_KEYPOINTS["right_knee"],
    "left_ankle":     MOVENET_KEYPOINTS["left_ankle"],
    "right_ankle":    MOVENET_KEYPOINTS["right_ankle"],
}


# Skeleton connections for drawing (pairs of MOVENET_KEYPOINTS indices).
POSE_CONNECTIONS = [
    # Torso
    (MOVENET_KEYPOINTS["left_shoulder"],  MOVENET_KEYPOINTS["right_shoulder"]),
    (MOVENET_KEYPOINTS["left_shoulder"],  MOVENET_KEYPOINTS["left_hip"]),
    (MOVENET_KEYPOINTS["right_shoulder"], MOVENET_KEYPOINTS["right_hip"]),
    (MOVENET_KEYPOINTS["left_hip"],       MOVENET_KEYPOINTS["right_hip"]),
    # Left arm
    (MOVENET_KEYPOINTS["left_shoulder"],  MOVENET_KEYPOINTS["left_elbow"]),
    (MOVENET_KEYPOINTS["left_elbow"],     MOVENET_KEYPOINTS["left_wrist"]),
    # Right arm
    (MOVENET_KEYPOINTS["right_shoulder"], MOVENET_KEYPOINTS["right_elbow"]),
    (MOVENET_KEYPOINTS["right_elbow"],    MOVENET_KEYPOINTS["right_wrist"]),
    # Left leg
    (MOVENET_KEYPOINTS["left_hip"],       MOVENET_KEYPOINTS["left_knee"]),
    (MOVENET_KEYPOINTS["left_knee"],      MOVENET_KEYPOINTS["left_ankle"]),
    # Right leg
    (MOVENET_KEYPOINTS["right_hip"],      MOVENET_KEYPOINTS["right_knee"]),
    (MOVENET_KEYPOINTS["right_knee"],     MOVENET_KEYPOINTS["right_ankle"]),
    # Head to shoulders
    (MOVENET_KEYPOINTS["nose"],           MOVENET_KEYPOINTS["left_shoulder"]),
    (MOVENET_KEYPOINTS["nose"],           MOVENET_KEYPOINTS["right_shoulder"]),
]


# Mapping: joint_name -> (point_a, vertex, point_c, angle_label).
JOINT_ANGLE_MAP = {
    "left_elbow":    ("left_shoulder",  "left_elbow",  "left_wrist",   "left_elbow_angle"),
    "right_elbow":   ("right_shoulder", "right_elbow", "right_wrist",  "right_elbow_angle"),
    "left_knee":     ("left_hip",       "left_knee",   "left_ankle",   "left_knee_angle"),
    "right_knee":    ("right_hip",      "right_knee",  "right_ankle",  "right_knee_angle"),
    "left_shoulder": ("left_elbow",     "left_shoulder", "left_hip",   "left_shoulder_angle"),
    "right_shoulder":("right_elbow",    "right_shoulder","right_hip",  "right_shoulder_angle"),
}


# ---------------------------------------------------------------------------
# MoveNet detector
# ---------------------------------------------------------------------------

class MoveNetPoseDetector:
    """Wrapper around MoveNet Lightning TFLite for landmark extraction."""

    # MoveNet Lightning expects 192×192 RGB uint8 input
    INPUT_SIZE = 192

    def __init__(self, model_path: str = MODEL_PATH):
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"MoveNet model not found: {model_path}\n"
                "Place 'movenet_lightning.tflite' in the project root."
            )
        self._interpreter = TFLiteInterpreter(model_path=model_path)
        self._interpreter.allocate_tensors()

        input_details  = self._interpreter.get_input_details()
        output_details = self._interpreter.get_output_details()

        self._input_index  = input_details[0]["index"]
        self._output_index = output_details[0]["index"]
        self._input_dtype  = input_details[0]["dtype"]   # uint8 for Lightning

    def detect(self, frame: np.ndarray) -> list:
        """
        Run MoveNet on a BGR frame and return a list of 17 landmark dicts.

        Each dict has keys: x, y, z (always 0.0), visibility (confidence score).
        Coordinates are normalized in [0, 1] relative to frame size.

        Returns a list of NUM_KEYPOINTS dicts even when no person is detected
        (all values set to 0.0).
        """
        # Resize and convert to RGB
        img = cv2.resize(frame, (self.INPUT_SIZE, self.INPUT_SIZE),
                         interpolation=cv2.INTER_AREA)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # Add batch dimension; cast to model's expected dtype
        input_tensor = np.expand_dims(img_rgb, axis=0).astype(self._input_dtype)

        self._interpreter.set_tensor(self._input_index, input_tensor)
        self._interpreter.invoke()

        # Output: [1, 1, 17, 3]  →  keypoints[y, x, score]
        keypoints_with_scores = self._interpreter.get_tensor(self._output_index)
        keypoints = keypoints_with_scores[0, 0]  # shape (17, 3)

        landmarks = []
        for kp in keypoints:
            y, x, score = float(kp[0]), float(kp[1]), float(kp[2])
            landmarks.append({
                "x": x,
                "y": y,
                "z": 0.0,
                "visibility": score,
            })
        return landmarks

    def close(self):
        """No-op — TFLite Interpreter has no explicit release method."""
        pass


# ---------------------------------------------------------------------------
# Helper functions (unchanged interface, no MediaPipe references)
# ---------------------------------------------------------------------------

def _get_joint_color(angle_diff: float) -> tuple:
    """
    Return a BGR color based on the angle difference (degrees).

    2-tier coloring:
        < 15 degrees  -> YELLOW (correct)
        >= 15 degrees -> RED    (needs correction)
    """
    if angle_diff < 15:
        return (0, 255, 255)   # Yellow (BGR)
    return (40, 40, 220)       # Red (BGR)


def _visible(landmark: dict) -> bool:
    return landmark.get("visibility", 0.0) > MIN_KEYPOINT_SCORE


def _compute_joint_colors(user_landmarks: list, ref_angles_frame: dict) -> dict:
    """
    For the current user frame, compute a color for each key joint
    by comparing the user's angle to the reference angle.

    Args:
        user_landmarks:   List of MoveNet landmark dicts for the user frame.
        ref_angles_frame: Dict of angle_label -> angle_value from reference.

    Returns:
        Dict of landmark_index -> BGR color tuple.
    """
    colors = {}
    for _, (pa_name, vx_name, pc_name, angle_label) in JOINT_ANGLE_MAP.items():
        vertex_idx = KEY_LANDMARKS.get(vx_name)
        pa_idx     = KEY_LANDMARKS.get(pa_name)
        pc_idx     = KEY_LANDMARKS.get(pc_name)

        if vertex_idx is None or pa_idx is None or pc_idx is None:
            continue

        if (pa_idx >= len(user_landmarks) or
                vertex_idx >= len(user_landmarks) or
                pc_idx >= len(user_landmarks)):
            continue

        lm_pa = user_landmarks[pa_idx]
        lm_vx = user_landmarks[vertex_idx]
        lm_pc = user_landmarks[pc_idx]

        if not (_visible(lm_pa) and _visible(lm_vx) and _visible(lm_pc)):
            continue

        user_angle = calculate_angle(
            {"x": lm_pa["x"], "y": lm_pa["y"]},
            {"x": lm_vx["x"], "y": lm_vx["y"]},
            {"x": lm_pc["x"], "y": lm_pc["y"]},
        )

        ref_angle = ref_angles_frame.get(angle_label)
        if ref_angle is None:
            continue

        diff = abs(user_angle - ref_angle)
        colors[vertex_idx] = _get_joint_color(diff)

    return colors


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def extract_pose_data(video_path: str, sample_rate: int = 2) -> tuple:
    """
    Extract pose landmark data from a video file using MoveNet.

    Args:
        video_path:  Path to the video file.
        sample_rate: Process every Nth frame (default: 2 for performance).

    Returns:
        tuple: (pose_data_list, total_frames)
            - pose_data_list: List of dicts, each containing frame landmarks.
            - total_frames:   Total number of frames in the video.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video file: {video_path}")

    detector = MoveNetPoseDetector()
    pose_data_list = []
    frame_index = 0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    while cap.isOpened():
        if frame_index % sample_rate != 0:
            grabbed = cap.grab()
            if not grabbed:
                break
            frame_index += 1
            continue

        success, frame = cap.read()
        if not success:
            break

        landmarks = detector.detect(frame)
        frame_data = {
            "frame_index": frame_index,
            "landmarks": {},
        }

        for name, idx in KEY_LANDMARKS.items():
            if idx < len(landmarks) and _visible(landmarks[idx]):
                lm = landmarks[idx]
                frame_data["landmarks"][name] = {
                    "x":          round(lm["x"], 6),
                    "y":          round(lm["y"], 6),
                    "z":          0.0,
                    "visibility": round(lm["visibility"], 4),
                }

        if frame_data["landmarks"]:
            pose_data_list.append(frame_data)

        frame_index += 1

    cap.release()
    detector.close()
    return pose_data_list, total_frames


def generate_skeleton_video(input_path: str, output_path: str,
                            target_width: int = 640, target_height: int = 480,
                            frame_skip: int = 3, output_fps: int = 15,
                            ref_angles_list: list = None,
                            pose_data_list: list = None) -> None:
    """
    Generate a video with skeleton overlay drawn on each frame.

    Args:
        input_path:      Path to input video file.
        output_path:     Path to output skeleton video file.
        target_width:    Output video width  (default: 640).
        target_height:   Output video height (default: 480).
        frame_skip:      Process every Nth frame (default: 3).
        output_fps:      Output video FPS (default: 15).
        ref_angles_list: Optional reference angles for coloring joints.
        pose_data_list:  Optional cached pose data to skip re-detection.

    When ref_angles_list is provided, key joints are colored based on whether
    the user's angle is close to the reference angle at that frame.
    """
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video file: {input_path}")

    output_ext = os.path.splitext(output_path)[1].lower()
    codec_candidates = ["VP80", "VP90"] if output_ext == ".webm" else ["avc1", "H264", "mp4v"]
    out = None
    for codec in codec_candidates:
        fourcc = cv2.VideoWriter_fourcc(*codec)
        out = cv2.VideoWriter(output_path, fourcc, output_fps, (target_width, target_height))
        if out.isOpened():
            break
        out.release()
    if out is None or not out.isOpened():
        raise ValueError(f"Cannot create output video: {output_path}")

    detector = MoveNetPoseDetector() if pose_data_list is None else None
    key_landmark_set = set(KEY_LANDMARKS.values())

    ref_count     = len(ref_angles_list) if ref_angles_list else 0
    enable_coloring = ref_angles_list is not None and ref_count > 0

    # Pre-index cached pose data by frame number for O(log n) lookup
    pose_frame_dict = {}
    pose_frame_keys = []
    if pose_data_list is not None:
        for pf in sorted(pose_data_list, key=lambda p: p["frame_index"]):
            fi = pf["frame_index"]
            # Reconstruct full landmark list (NUM_KEYPOINTS entries)
            landmarks = [{"x": 0.0, "y": 0.0, "z": 0.0, "visibility": 0.0}
                         for _ in range(NUM_KEYPOINTS)]
            for name, idx in KEY_LANDMARKS.items():
                if name in pf["landmarks"]:
                    landmarks[idx] = pf["landmarks"][name]
            pose_frame_dict[fi] = landmarks
            pose_frame_keys.append(fi)

    frame_index          = 0
    processed_frame_count = 0
    total_video_frames   = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    approx_output_frames = max(1, total_video_frames // frame_skip)

    while cap.isOpened():
        if frame_index % frame_skip != 0:
            grabbed = cap.grab()
            if not grabbed:
                break
            frame_index += 1
            continue

        success, frame = cap.read()
        if not success:
            break

        frame = cv2.resize(frame, (target_width, target_height),
                           interpolation=cv2.INTER_AREA)

        # Choose landmarks source: cached dict > live detector > empty
        if pose_frame_keys:
            pos = bisect.bisect_left(pose_frame_keys, frame_index)
            candidates = []
            if pos < len(pose_frame_keys):
                candidates.append(pose_frame_keys[pos])
            if pos > 0:
                candidates.append(pose_frame_keys[pos - 1])
            nearest_key = min(candidates, key=lambda k: abs(k - frame_index))
            landmarks = pose_frame_dict[nearest_key]
        elif detector is not None:
            landmarks = detector.detect(frame)
        else:
            landmarks = [{"x": 0.0, "y": 0.0, "z": 0.0, "visibility": 0.0}
                         for _ in range(NUM_KEYPOINTS)]

        # Convert normalized coords to pixel coords
        pixel_coords = []
        for lm in landmarks:
            cx = int(lm["x"] * target_width)
            cy = int(lm["y"] * target_height)
            pixel_coords.append((cx, cy))

        # Compute per-joint colors if reference angles are available
        joint_colors = {}
        if enable_coloring:
            ref_idx = int(processed_frame_count * ref_count / approx_output_frames)
            ref_idx = min(ref_idx, ref_count - 1)
            ref_angles_frame = ref_angles_list[ref_idx]["angles"]
            joint_colors = _compute_joint_colors(landmarks, ref_angles_frame)

        # Draw skeleton connections
        for start_idx, end_idx in POSE_CONNECTIONS:
            if (start_idx < len(landmarks) and end_idx < len(landmarks) and
                    _visible(landmarks[start_idx]) and _visible(landmarks[end_idx])):
                cv2.line(frame, pixel_coords[start_idx], pixel_coords[end_idx],
                         (220, 220, 220), 1, cv2.LINE_AA)

        # Draw keypoint circles
        for idx, (cx, cy) in enumerate(pixel_coords):
            if not _visible(landmarks[idx]):
                continue
            if idx in key_landmark_set:
                color = joint_colors.get(idx, (0, 255, 255))
                cv2.circle(frame, (cx, cy), 4, color, -1, cv2.LINE_AA)
                cv2.circle(frame, (cx, cy), 5, color,  1, cv2.LINE_AA)
            else:
                cv2.circle(frame, (cx, cy), 2, (210, 210, 210), -1, cv2.LINE_AA)

        out.write(frame)
        frame_index           += 1
        processed_frame_count += 1

    cap.release()
    if detector is not None:
        detector.close()
    out.release()
