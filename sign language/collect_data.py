"""
STEP 1: DATA COLLECTION (2 Hands)
==================================
Opens the webcam and collects images per sign class.

Run:
    python collect_data.py

Controls:
    'Q' — when ready for this sign, press to start capture (see PRE_CAPTURE_DELAY_SEC in config.py)
    'S' — skip current sign
    'ESC' — exit the entire process

Tips:
    - Vary angles and poses per sign
    - Use good lighting
    - Keep both hands in frame if the sign uses two hands
"""

import math
import os
import cv2
import time

import config


def precapture_pause(
    cap: cv2.VideoCapture,
    delay_sec: float,
    banner_h: int,
    sign_name_en: str,
) -> bool:
    """After pressing Q: countdown overlay before first frame. False if ESC."""
    if delay_sec <= 0:
        return True

    deadline = time.perf_counter() + float(delay_sec)
    fmt_en = "Starting capture in {}s — hold your pose"

    while True:
        now = time.perf_counter()
        if now >= deadline:
            break
        remaining = max(1, int(math.ceil(deadline - now)))

        ret, frame = cap.read()
        if not ret:
            continue
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]

        cv2.rectangle(frame, (0, 0), (w, banner_h), config.COLOR_BLACK, -1)

        countdown_str = str(remaining)
        font_scale_big = min(8.0, w / 200.0)
        thick = max(8, min(14, int(font_scale_big * 2)))
        (tw, th), bl = cv2.getTextSize(
            countdown_str, cv2.FONT_HERSHEY_SIMPLEX, font_scale_big, thick
        )
        cx = (w - tw) // 2
        cy = h // 2 + bl // 2
        cv2.putText(
            frame,
            countdown_str,
            (cx, cy),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale_big,
            config.COLOR_WHITE,
            thick,
            cv2.LINE_AA,
        )

        subtitle = fmt_en.format(remaining)
        cv2.putText(
            frame,
            subtitle,
            (20, min(banner_h - 28, banner_h // 2 + 40)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.72,
            config.COLOR_YELLOW,
            2,
        )
        cv2.putText(
            frame,
            f"Sign: {sign_name_en}",
            (20, banner_h // 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            config.COLOR_GREEN,
            2,
        )

        cv2.imshow(config.WINDOW_NAME, frame)
        key = cv2.waitKey(30) & 0xFF
        if key == 27:
            return False
    return True


def main():
    config.ensure_data_dir()

    cap = cv2.VideoCapture(config.CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)

    if not cap.isOpened():
        print("[ERROR] Could not open camera. Check that it is connected.")
        return

    print("=" * 60)
    print("SIGN LANGUAGE DATA COLLECTION (2 HANDS)")
    print("=" * 60)
    print(f"Total signs: {len(config.SIGNS)}")
    print(f"Samples per sign: {config.DATASET_SIZE}")
    print(f"Total images to collect: {len(config.SIGNS) * config.DATASET_SIZE}")
    print("=" * 60)

    banner_h = 100

    for class_id, sign_name_en in config.SIGNS.items():
        class_dir = os.path.join(config.DATA_DIR, str(class_id))
        existing = len(os.listdir(class_dir))

        if existing >= config.DATASET_SIZE:
            print(f"[SKIP] Class {class_id} ({sign_name_en}) - already has {existing} images")
            continue

        print(f"\n[CLASS {class_id}] Collecting: '{sign_name_en}'")
        print("    Perform the sign with both hands visible, then press 'Q'...")

        ready = False
        while not ready:
            ret, frame = cap.read()
            if not ret:
                continue
            frame = cv2.flip(frame, 1)

            cv2.rectangle(frame, (0, 0), (frame.shape[1], banner_h), config.COLOR_BLACK, -1)
            cv2.putText(
                frame,
                f"Class {class_id}: {sign_name_en}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                config.COLOR_GREEN,
                2,
            )
            cv2.putText(
                frame,
                "Press 'Q' to start | 'S' to skip | 'ESC' to exit",
                (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                config.COLOR_YELLOW,
                2,
            )

            cv2.imshow(config.WINDOW_NAME, frame)
            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                ready = True
            elif key == ord("s"):
                print(f"    [SKIPPED] Class {class_id}")
                ready = "skip"
            elif key == 27:
                print("\n[EXIT] User exited.")
                cap.release()
                cv2.destroyAllWindows()
                return

        if ready == "skip":
            continue

        counter = existing
        print(f"    Collecting {config.DATASET_SIZE - existing} more images...")

        pause = float(getattr(config, "PRE_CAPTURE_DELAY_SEC", 0) or 0)
        if pause > 0:
            print(f"    Pause {pause}s after Q — arrange your hands, then stay still.")
            if not precapture_pause(cap, pause, banner_h, sign_name_en):
                cap.release()
                cv2.destroyAllWindows()
                print("\n[EXIT] Cancelled during countdown (ESC).")
                return

        while counter < config.DATASET_SIZE:
            ret, frame = cap.read()
            if not ret:
                continue
            frame = cv2.flip(frame, 1)

            display_frame = frame.copy()
            cv2.rectangle(
                display_frame, (0, 0), (frame.shape[1], banner_h), config.COLOR_BLACK, -1
            )
            cv2.putText(
                display_frame,
                f"COLLECTING: {sign_name_en}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                config.COLOR_RED,
                2,
            )
            cv2.putText(
                display_frame,
                f"Progress: {counter}/{config.DATASET_SIZE}",
                (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                config.COLOR_WHITE,
                2,
            )

            progress_width = int((counter / config.DATASET_SIZE) * (frame.shape[1] - 40))
            cv2.rectangle(
                display_frame,
                (20, frame.shape[0] - 40),
                (20 + progress_width, frame.shape[0] - 20),
                config.COLOR_GREEN,
                -1,
            )

            cv2.imshow(config.WINDOW_NAME, display_frame)
            cv2.waitKey(1)

            img_path = os.path.join(class_dir, f"{counter}.jpg")
            cv2.imwrite(img_path, frame)
            counter += 1

            time.sleep(config.COLLECTION_DELAY)

        print(f"    [DONE] Class {class_id} - {counter} images saved")

    cap.release()
    cv2.destroyAllWindows()

    print("\n" + "=" * 60)
    print("DATA COLLECTION COMPLETE!")
    print("=" * 60)
    print(f"All images saved in: {config.DATA_DIR}/")
    print("\nNext step: python create_dataset.py")


if __name__ == "__main__":
    main()
