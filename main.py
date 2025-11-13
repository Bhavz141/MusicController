import threading
import cv2
import mediapipe as mp
import numpy as np
import pyautogui
import time
from PIL import Image, ImageTk
import math

def detect_gesture(landmark, previous_index_x = None):
    pts = np.array([[lm.x, lm.y, lm.z] for lm in landmark], dtype=float)

    def angle_deg(a, b):
        a = np.asarray(a, dtype=float)
        b = np.asarray(b, dtype=float)
        na = np.linalg.norm(a)
        nb = np.linalg.norm(b)
        if na == 0 or nb == 0:
            return 0.0
        cos = np.dot(a, b) / (na * nb)
        cos = max(-1.0, min(1.0, cos))
        return np.degrees(np.arccos(cos))

    idx = {
        "wrist": 0,
        "thumb_mcp": 2, "thumb_ip": 3, "thumb_tip": 4,
        "index_mcp": 5, "index_pip": 6, "index_tip": 8,
        "middle_mcp": 9, "middle_pip": 10, "middle_tip": 12,
        "ring_mcp": 13, "ring_pip": 14, "ring_tip": 16,
        "pinky_mcp": 17, "pinky_pip": 18, "pinky_tip": 20
    }

    # angle-based "extended" test:
    # at the pip (or ip for thumb) compute angle between vector to mcp and to tip.
    # when finger is straight those vectors point roughly opposite -> angle ~ 180 deg.
    ANGLE_EXTENDED_THRESH = 150.0

    def is_extended_by_angle(mcp_i, pip_i, tip_i):
        v1 = pts[mcp_i, :2] - pts[pip_i, :2]
        v2 = pts[tip_i, :2] - pts[pip_i, :2]
        ang = angle_deg(v1, v2)
        return ang > ANGLE_EXTENDED_THRESH

    extended = {
        "thumb": is_extended_by_angle(idx["thumb_mcp"], idx["thumb_ip"], idx["thumb_tip"]),
        "index": is_extended_by_angle(idx["index_mcp"], idx["index_pip"], idx["index_tip"]),
        "middle": is_extended_by_angle(idx["middle_mcp"], idx["middle_pip"], idx["middle_tip"]),
        "ring": is_extended_by_angle(idx["ring_mcp"], idx["ring_pip"], idx["ring_tip"]),
        "pinky": is_extended_by_angle(idx["pinky_mcp"], idx["pinky_pip"], idx["pinky_tip"]),
    }

    n_extended = sum(1 for v in extended.values() if v)
    pinch_dist = np.linalg.norm(pts[idx["thumb_tip"], :2] - pts[idx["index_tip"], :2])
    index_x = pts[idx["index_tip"], 0]

    hand_scale = np.linalg.norm(pts[idx["wrist"], :2] - pts[idx["middle_mcp"], :2])
    if hand_scale <= 1e-6:
        hand_scale = 1e-6
    pinch_ratio = pinch_dist / hand_scale

    v_index = pts[idx["index_tip"], :2] - pts[idx["index_pip"], :2]
    v_mag = np.linalg.norm(v_index)
    v_rel = v_mag / hand_scale
    angle_deg_val = math.degrees(math.atan2(v_index[1], v_index[0]))  # +y is down in image coords

    H_ANGLE = 45.0
    H_MAG = 0.20

    if extended.get("index", False) and v_rel > H_MAG:
        if abs(angle_deg_val) <= H_ANGLE:
            return "index_right", {"dx": None, "index_x": index_x, "v_rel": v_rel, "angle": angle_deg_val, "pinch_ratio": pinch_ratio}
        if abs(angle_deg_val) >= 180.0 - H_ANGLE:
            return "index_left", {"dx": None, "index_x": index_x, "v_rel": v_rel, "angle": angle_deg_val, "pinch_ratio": pinch_ratio}

    PINCH_RATIO_CLOSE = 0.6
    PINCH_RATIO_SPREAD = 1.0
    LATERAL_DX_THRESH = 0.04

    if n_extended == 0:
        return "fist", {"extended": extended, "pinch_dist": pinch_dist, "index_x": index_x, "pinch_ratio": pinch_ratio}
    if n_extended >= 4:
        return "open", {"extended": extended, "pinch_dist": pinch_dist, "index_x": index_x, "pinch_ratio": pinch_ratio}
    if pinch_ratio < PINCH_RATIO_CLOSE:
        return "pinch", {"extended": extended, "pinch_dist": pinch_dist, "pinch_ratio": pinch_ratio, "index_x": index_x}
    if pinch_ratio > PINCH_RATIO_SPREAD:
        return "thumb_index_spread", {"extended": extended, "pinch_dist": pinch_dist, "pinch_ratio": pinch_ratio, "index_x": index_x}

    if previous_index_x is not None and extended["index"]:
        dx = index_x - previous_index_x
        if dx > LATERAL_DX_THRESH:
            return "index_right", {"dx": dx, "index_x": index_x, "pinch_dist": pinch_dist, "pinch_ratio": pinch_ratio}
        if dx < -LATERAL_DX_THRESH:
            return "index_left", {"dx": dx, "index_x": index_x, "pinch_dist": pinch_dist, "pinch_ratio": pinch_ratio}

    return "unknown", {"extended": extended, "pinch_dist": pinch_dist, "pinch_ratio": pinch_ratio, "index_x": index_x}

def camera(shared_state, stop_event):
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Cannot open camera")
        return

    hands = mp.solutions.hands.Hands(min_detection_confidence=0.4, min_tracking_confidence=0.3)
    mp_drawings = mp.solutions.drawing_utils

    prev_index_x = None
    prev_gesture = None
    last_action_time = 0.0
    gesture_cooldown = 0.25

    is_playing = True
    last_volume_time = 0.0
    volume_interval = 0.08
    last_track_time = 0.5


    stable_count = 0
    STABLE_REQUIRED = 3

    try:
        while not stop_event.is_set():
            ret, frame = cap.read()
            if not ret:
                time.sleep(0.01)
                continue

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb)
            hand_detect = bool(results.multi_hand_landmarks)

            gesture = "No hand"
            info = {}

            if hand_detect:
                hand_landmarks = results.multi_hand_landmarks[0]
                mp_drawings.draw_landmarks(frame, hand_landmarks, mp.solutions.hands.HAND_CONNECTIONS)

                gesture, info = detect_gesture(hand_landmarks.landmark, prev_index_x)

                idx_x = info.get("index_x")
                dx = None
                if prev_index_x is not None and idx_x is not None:
                    dx = idx_x - prev_index_x
                if idx_x is not None:
                    prev_index_x = idx_x

                LATERAL_IMMEDIATE_THRESH = 0.02
                is_lateral = gesture.startswith("index_") or (dx is not None and abs(dx) > LATERAL_IMMEDIATE_THRESH)

                if not is_lateral:
                    if gesture == prev_gesture:
                        stable_count += 1
                    else:
                        stable_count = 1
                    prev_gesture = gesture

                confirmed = is_lateral or stable_count >= STABLE_REQUIRED
                if confirmed:
                    with shared_state["lock"]:
                        shared_state["gesture"] = gesture
                        shared_state["pinch_ratio"] = info.get("pinch_ratio")
                        shared_state["v_rel"] = info.get("v_rel")
                        shared_state["angle"] = info.get("angle")
                        shared_state["index_x"] = info.get("index_x")
                        shared_state["dx"] = dx
                        shared_state["hand_detect"] = True

                    enabled = shared_state.get("enabled", True)
                    now = time.time()
                    if enabled:
                        if gesture == "fist" and is_playing and now - last_action_time > gesture_cooldown:
                            pyautogui.press("space")
                            is_playing = False
                            last_action_time = now
                        elif gesture == "open" and not is_playing and now - last_action_time > gesture_cooldown:
                            pyautogui.press("space")
                            is_playing = True
                            last_action_time = now
                        if gesture == "index_right" and now - last_action_time > last_track_time:
                            pyautogui.press("nexttrack")
                            last_action_time = now
                        if gesture == "index_left" and now - last_action_time > last_track_time:
                            pyautogui.press("prevtrack")
                            last_action_time = now

                        pr = info.get("pinch_ratio")
                        if pr is not None:
                            if gesture == "pinch" and now - last_volume_time > volume_interval:
                                pyautogui.press('volumedown')
                                last_volume_time = now
                            elif gesture == "thumb_index_spread" and now - last_volume_time > volume_interval:
                                pyautogui.press('volumeup')
                                last_volume_time = now

            else:
                with shared_state["lock"]:
                    shared_state["hand_detect"] = False
                prev_gesture = None
                stable_count = 0
                prev_index_x = None 

            with shared_state["lock"]:
                gt = shared_state.get("gesture", "No hand")
                pr = shared_state.get("pinch_ratio")
                vr = shared_state.get("v_rel")
                ang = shared_state.get("angle")
            status_text = f"{gt}"
            cv2.putText(frame, status_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2, cv2.LINE_AA)
            if pr is not None:
                cv2.putText(frame, f"pinch_ratio:{pr:.2f}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200,200,0), 1)
            if vr is not None:
                cv2.putText(frame, f"v_rel:{vr:.2f}", (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200,200,0), 1)
            if ang is not None:
                cv2.putText(frame, f"angle:{ang:.1f}", (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200,200,0), 1)

            cv2.imshow("Camera", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                stop_event.set()
                break

    finally:
        hands.close()
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    shared_state = {
        "lock": threading.Lock(),
        "gesture": "No hand",
        "pinch_ratio": None,
        "v_rel": None,
        "angle": None,
        "index_x": None,
        "dx": None,
        "hand_detect": False,
        "enabled": True,
    }
    stop_event = threading.Event()
    try:
        camera(shared_state, stop_event)
    except KeyboardInterrupt:
        stop_event.set()