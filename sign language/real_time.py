"""
STEP 5: REAL-TIME SIGN LANGUAGE DETECTION (2 Hands + Voice)
============================================================
Opens the camera, detects two-hand signs in real time, draws overlays, and speaks predictions.

Controls:
    'C' = Clear sentence
    'V' = Voice on/off
    'B' = Bengali/English toggle
    'Q' or 'ESC' = Quit
"""

import os
import time
import pickle
import threading
import queue

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import (
    HandLandmarker,
    HandLandmarkerOptions,
    RunningMode,
)
import pyttsx3

import config
from create_dataset import extract_hand_features
from voice_helpers import apply_pyttsx3_voice, speak_edge_bengali

_PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_ASSET_PATH = os.path.join(_PROJECT_DIR, "hand_landmarker.task")


class VoiceEngine:
    """Runs TTS on a background thread so the UI stays responsive."""

    def __init__(self, rate=150, volume=1.0):
        self.queue = queue.Queue()
        self.enabled = True
        self.rate = rate
        self.volume = volume
        self.thread = threading.Thread(target=self._worker, daemon=True)
        self.thread.start()

    def _worker(self):
        engine = pyttsx3.init()
        engine.setProperty("rate", self.rate)
        engine.setProperty("volume", self.volume)

        custom_bn = (getattr(config, "CUSTOM_BENGALI_VOICE_ID", None) or "").strip() or None

        init_desc = apply_pyttsx3_voice(
            engine, getattr(config, "USE_BENGALI", False), custom_bn
        )
        print(f"[VOICE] pyttsx3 initial: {init_desc}")
        if getattr(config, "USE_EDGE_BENGALI_TTS", False):
            vn = getattr(config, "EDGE_BENGALI_VOICE", "bn-BD-NabanitaNeural")
            print(f"[VOICE] Bengali mode: Edge neural ({vn})")
        elif getattr(config, "USE_BENGALI", False):
            print(
                "[VOICE] Tip: For better Bengali, set USE_EDGE_BENGALI_TTS = True in config "
                "and install edge-tts."
            )

        while True:
            item = self.queue.get()
            if item is None:
                break

            text, bengali_mode = item if isinstance(item, tuple) else (item, False)

            try:
                use_edge = bengali_mode and getattr(config, "USE_EDGE_BENGALI_TTS", False)
                if use_edge and speak_edge_bengali(
                    text,
                    getattr(config, "EDGE_BENGALI_VOICE", "bn-BD-NabanitaNeural"),
                ):
                    continue

                apply_pyttsx3_voice(engine, bengali_mode, custom_bn)
                engine.say(text)
                engine.runAndWait()
            except Exception as e:
                print(f"[VOICE ERROR] {e}")

    def speak(self, text, *, bengali: bool):
        if self.enabled and text:
            self.queue.put((text, bengali))

    def toggle(self):
        self.enabled = not self.enabled
        return self.enabled


def get_features_from_result(result):
    """Build the 84-dim feature vector from a HandLandmarker result."""
    if not result.hand_landmarks:
        return None, []

    left_features = [0.0] * config.FEATURES_PER_HAND
    right_features = [0.0] * config.FEATURES_PER_HAND
    found_any = False
    detected_hands = []

    for idx, landmarks in enumerate(result.hand_landmarks):
        hand_label = "Right"
        if result.handedness and idx < len(result.handedness):
            hand_label = result.handedness[idx][0].category_name

        features = extract_hand_features(landmarks)
        found_any = True
        detected_hands.append(hand_label)

        if hand_label == "Left":
            left_features = features
        else:
            right_features = features

    if not found_any:
        return None, []

    return left_features + right_features, detected_hands


def _hand_side_label(name: str, bengali: bool) -> str:
    """MediaPipe handedness for overlay — roman Bangla when Bangla HUD mode."""
    if not bengali:
        return name
    return {"Left": "baam", "Right": "daan"}.get(name, name)


def draw_hand_landmarks(frame, result):
    """Draw hand skeleton on the frame."""
    if not result.hand_landmarks:
        return

    h, w = frame.shape[:2]
    connections = [
        (0, 1), (1, 2), (2, 3), (3, 4),
        (0, 5), (5, 6), (6, 7), (7, 8),
        (5, 9), (9, 10), (10, 11), (11, 12),
        (9, 13), (13, 14), (14, 15), (15, 16),
        (13, 17), (17, 18), (18, 19), (19, 20),
        (0, 17),
    ]

    for landmarks in result.hand_landmarks:
        points = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]

        for start, end in connections:
            if start < len(points) and end < len(points):
                cv2.line(frame, points[start], points[end], config.COLOR_GREEN, 2)

        for pt in points:
            cv2.circle(frame, pt, 5, config.COLOR_RED, -1)


def draw_ui(frame, predicted_sign, confidence, sentence, voice_enabled, bengali_mode, detected_hands):
    """Overlay status text — Bangla HUD uses roman letters only (readable with cv2 font)."""
    h, w = frame.shape[:2]

    hud_right_x = w - 380

    cv2.rectangle(frame, (0, 0), (w, 110), config.COLOR_BLACK, -1)

    if bengali_mode:
        if predicted_sign:
            color = config.COLOR_GREEN if confidence >= config.PREDICTION_CONFIDENCE_THRESHOLD else config.COLOR_YELLOW
            cv2.putText(frame, f"Chinha: {predicted_sign}", (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)
            cv2.putText(
                frame,
                f"Nishchoyota: {confidence * 100:.1f}%",
                (20, 85),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                config.COLOR_WHITE,
                2,
            )
        else:
            cv2.putText(frame, "Haat dekhan webcam shamne...", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.92, config.COLOR_YELLOW, 2)

        labeled = [_hand_side_label(h, True) for h in detected_hands]
        inner = ", ".join(labeled) if labeled else "kichhu nei"
        hands_info = f"Haat: {len(detected_hands)} ({inner})"

        vo = "chaloo" if voice_enabled else "bondho"
        lang = "Bangla (roman)"
        help_line = "[C] bakyo muchen  [V] kantha  [B] ENG/BN  [Q] quit"
    else:
        if predicted_sign:
            color = config.COLOR_GREEN if confidence >= config.PREDICTION_CONFIDENCE_THRESHOLD else config.COLOR_YELLOW
            cv2.putText(frame, f"Sign: {predicted_sign}", (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)
            cv2.putText(frame, f"Confidence: {confidence*100:.1f}%", (20, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.7, config.COLOR_WHITE, 2)
        else:
            cv2.putText(frame, "Show your hand(s)...", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.0, config.COLOR_YELLOW, 2)

        labeled = [_hand_side_label(h, False) for h in detected_hands]
        inner = ", ".join(labeled) if labeled else "none"
        hands_info = f"Hands: {len(detected_hands)} ({inner})"

        vo = "ON" if voice_enabled else "OFF"
        lang = "English"
        help_line = "[C]lear  [V]oice toggle  [B] Bangla toggle  [Q]uit"

    cv2.putText(frame, hands_info, (hud_right_x, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, config.COLOR_WHITE, 2)

    voice_color = config.COLOR_GREEN if voice_enabled else config.COLOR_RED
    if bengali_mode:
        cv2.putText(frame, f"Kontho: {vo}", (hud_right_x, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, voice_color, 2)
        cv2.putText(frame, f"Bhasha: {lang}", (hud_right_x, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.5, config.COLOR_WHITE, 2)
    else:
        cv2.putText(frame, f"Voice: {vo}", (hud_right_x, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, voice_color, 2)
        cv2.putText(frame, f"Lang: {lang}", (hud_right_x, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, config.COLOR_WHITE, 2)

    bottom_bar = 110
    cv2.rectangle(frame, (0, h - bottom_bar), (w, h), config.COLOR_BLACK, -1)

    label = "bakyo:" if bengali_mode else "Sentence:"
    cv2.putText(frame, label, (20, h - 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, config.COLOR_YELLOW, 2)
    display_sentence = sentence if sentence else ("(khaali)" if bengali_mode else "(empty)")
    if len(display_sentence) > 60:
        display_sentence = "..." + display_sentence[-57:]
    cv2.putText(frame, display_sentence, (20, h - 48), cv2.FONT_HERSHEY_SIMPLEX, 0.85, config.COLOR_WHITE, 2)
    cv2.putText(frame, help_line, (20, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, config.COLOR_YELLOW, 1)


def main():
    if not os.path.exists(config.MODEL_PATH):
        print(f"[ERROR] Model not found: {config.MODEL_PATH}")
        print("Run these first:")
        print("  1. py collect_data.py")
        print("  2. py create_dataset.py")
        print("  3. py train_model.py")
        return

    if not os.path.exists(MODEL_ASSET_PATH):
        print(f"[ERROR] hand_landmarker.task not found at: {MODEL_ASSET_PATH}")
        return

    print("=" * 60)
    print("REAL-TIME SIGN LANGUAGE DETECTION (2 HANDS)")
    print("=" * 60)
    if getattr(config, "USE_BENGALI", False):
        print("[UI] Bangla HUD uses roman letters; TTS uses Bangla unicode from SIGNS_BENGALI_VOICE.")
    print("Loading model...")

    with open(config.MODEL_PATH, "rb") as f:
        model_dict = pickle.load(f)
    ml_model = model_dict["model"]

    print("Initializing voice engine...")
    voice = VoiceEngine(rate=config.VOICE_RATE, volume=config.VOICE_VOLUME)
    bengali_mode = config.USE_BENGALI

    print("Starting hand detector...")
    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_ASSET_PATH),
        running_mode=RunningMode.IMAGE,
        num_hands=config.MAX_HANDS,
        min_hand_detection_confidence=config.MIN_DETECTION_CONFIDENCE,
        min_hand_presence_confidence=config.MIN_TRACKING_CONFIDENCE,
    )
    detector = HandLandmarker.create_from_options(options)

    print("Starting camera...")
    cap = cv2.VideoCapture(config.CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)

    if not cap.isOpened():
        print("[ERROR] Camera failed to open!")
        return

    print("Camera ready! Show your hand sign...")
    print("=" * 60)

    sentence = ""
    last_spoken_class_id = None  # int; None after hand lost so the same sign can speak again
    last_spoken_time = -999.0
    last_detected_time = time.time()
    stable_candidate_class_id = None
    stable_candidate_count = 0
    stable_frames_required = 4  # prevent repeated speech from frame-level jitter

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        result = detector.detect(mp_image)

        predicted_sign = None
        confidence = 0.0
        detected_hands = []

        draw_hand_landmarks(frame, result)

        features, detected_hands = get_features_from_result(result)
        if features is None:
            stable_candidate_class_id = None
            stable_candidate_count = 0
        else:
            features_array = np.asarray(features).reshape(1, -1)
            prediction = ml_model.predict(features_array)[0]
            probabilities = ml_model.predict_proba(features_array)[0]
            confidence = float(np.max(probabilities))

            predicted_sign = config.get_sign_name(prediction, bengali=bengali_mode)
            speak_text = (
                config.get_sign_name(prediction, bengali=bengali_mode, for_voice=True)
                if bengali_mode
                else predicted_sign
            )
            last_detected_time = time.time()

            if confidence >= config.PREDICTION_CONFIDENCE_THRESHOLD:
                now = time.time()
                class_id = int(prediction)
                if class_id == stable_candidate_class_id:
                    stable_candidate_count += 1
                else:
                    stable_candidate_class_id = class_id
                    stable_candidate_count = 1

                if (
                    stable_candidate_count >= stable_frames_required
                    and class_id != last_spoken_class_id
                    and (now - last_spoken_time >= config.SPEAK_MIN_INTERVAL_SEC)
                ):
                    if sentence and not sentence.endswith(" "):
                        sentence += " "
                    sentence += predicted_sign
                    voice.speak(speak_text, bengali=bengali_mode)
                    last_spoken_class_id = class_id
                    last_spoken_time = now
                    print(f"[DETECTED] {predicted_sign} ({confidence*100:.1f}%)")
            else:
                stable_candidate_class_id = None
                stable_candidate_count = 0

        if time.time() - last_detected_time > config.SENTENCE_RESET_TIME and sentence:
            print(f"[RESET] Sentence cleared: '{sentence}'")
            sentence = ""
            last_spoken_class_id = None

        draw_ui(frame, predicted_sign, confidence, sentence, voice.enabled, bengali_mode, detected_hands)
        cv2.imshow(config.WINDOW_NAME, frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q") or key == 27:
            break
        elif key == ord("c"):
            sentence = ""
            last_spoken_class_id = None
            print("[CLEARED] Sentence reset")
        elif key == ord("v"):
            state = voice.toggle()
            print(f"[VOICE] {'ON' if state else 'OFF'}")
        elif key == ord("b"):
            bengali_mode = not bengali_mode
            print(f"[LANGUAGE] {'Bengali' if bengali_mode else 'English'}")

    cap.release()
    cv2.destroyAllWindows()
    detector.close()
    print("\n[EXIT] Application closed.")


if __name__ == "__main__":
    main()
