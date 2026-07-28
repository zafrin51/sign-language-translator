"""
STEP 2: FEATURE EXTRACTION (2 Hands) — MediaPipe Tasks API
============================================================
Extracts hand landmarks (features) from all collected images.

Run:
    python create_dataset.py

Output:
    data.pickle — features and labels saved here.
"""

import os
import pickle
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import (
    HandLandmarker,
    HandLandmarkerOptions,
    RunningMode,
)

import config

MODEL_ASSET_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "hand_landmarker.task"
)


def extract_hand_features(landmarks):
    """
    Normalize 42 (x, y) values from one hand's 21 landmarks.
    """
    x_coords = [lm.x for lm in landmarks]
    y_coords = [lm.y for lm in landmarks]

    min_x, min_y = min(x_coords), min(y_coords)
    range_x = max(x_coords) - min_x or 1e-6
    range_y = max(y_coords) - min_y or 1e-6

    features = []
    for lm in landmarks:
        features.append((lm.x - min_x) / range_x)
        features.append((lm.y - min_y) / range_y)
    return features


def process_image(image_path, detector):
    """
    Process one image; return an 84-dim feature vector (two hands) or None.
    """
    img = cv2.imread(image_path)
    if img is None:
        return None

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
    result = detector.detect(mp_image)

    if not result.hand_landmarks:
        return None

    left_features = [0.0] * config.FEATURES_PER_HAND
    right_features = [0.0] * config.FEATURES_PER_HAND
    found_any = False

    for idx, landmarks in enumerate(result.hand_landmarks):
        hand_label = "Right"
        if result.handedness and idx < len(result.handedness):
            hand_label = result.handedness[idx][0].category_name

        features = extract_hand_features(landmarks)
        found_any = True

        if hand_label == "Left":
            left_features = features
        else:
            right_features = features

    if not found_any:
        return None

    return left_features + right_features


def main():
    if not os.path.exists(config.DATA_DIR):
        print(f"[ERROR] Data directory not found: {config.DATA_DIR}")
        print("Run 'python collect_data.py' first.")
        return

    if not os.path.exists(MODEL_ASSET_PATH):
        print(f"[ERROR] hand_landmarker.task not found at: {MODEL_ASSET_PATH}")
        return

    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_ASSET_PATH),
        running_mode=RunningMode.IMAGE,
        num_hands=config.MAX_HANDS,
        min_hand_detection_confidence=config.MIN_DETECTION_CONFIDENCE,
    )
    detector = HandLandmarker.create_from_options(options)

    data = []
    labels = []

    print("=" * 60)
    print("FEATURE EXTRACTION (2 HANDS)")
    print("=" * 60)

    total_images = 0
    skipped_images = 0

    for class_id_str in sorted(
        os.listdir(config.DATA_DIR),
        key=lambda x: int(x) if x.isdigit() else -1,
    ):
        class_dir = os.path.join(config.DATA_DIR, class_id_str)
        if not os.path.isdir(class_dir):
            continue

        sign_name = config.get_sign_name(class_id_str)
        images = os.listdir(class_dir)
        print(f"\n[CLASS {class_id_str}] {sign_name} - {len(images)} images")

        class_success = 0
        class_skip = 0

        for img_name in images:
            img_path = os.path.join(class_dir, img_name)
            features = process_image(img_path, detector)
            total_images += 1

            if features is None:
                skipped_images += 1
                class_skip += 1
                continue

            data.append(features)
            labels.append(class_id_str)
            class_success += 1

        print(f"    Extracted: {class_success} | Skipped (no hand): {class_skip}")

    detector.close()

    if len(data) == 0:
        print("\n[ERROR] No features extracted!")
        return

    with open(config.DATASET_PATH, "wb") as f:
        pickle.dump({"data": data, "labels": labels}, f)

    print("\n" + "=" * 60)
    print("FEATURE EXTRACTION COMPLETE!")
    print("=" * 60)
    print(f"Total images processed: {total_images}")
    print(f"Successfully extracted:  {len(data)}")
    print(f"Skipped (no hand):       {skipped_images}")
    print(f"Feature vector size:     {len(data[0])}")
    print(f"Saved to:                {config.DATASET_PATH}")
    print("\nNext step: python train_model.py")


if __name__ == "__main__":
    main()
