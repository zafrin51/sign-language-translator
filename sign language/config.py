"""
Sign Language Project - Configuration File
==========================================
Customize settings and sign labels here.
"""

import os
import sys

# Avoid Bengali/Unicode print errors in some Windows terminals
try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

# ============================================================
# SIGNS LIST - add or remove signs as needed
# ============================================================
# Format: {class_id: "Sign Name"}
# class_id = 0, 1, 2, ... (sequential)

SIGNS = {
    0: "Hello",
    1: "Thank You",
    2: "Sorry",
    3: "Yes",
    4: "i",
    5: "you",

    
}

# Bengali mode: Roman letters so OpenCV HUD reads clearly (Banglish style)
SIGNS_BENGALI_ROMAN = {
    0: "hello",
    1: "Dhonnobad",
    2: "Dukkhito",
    3: "Hya",
    4: "ami",
    5: "tumake",
    
   
}

# Same signs in Bangla Unicode — used only for TTS (Edge Neural / BN voice sounds natural)
SIGNS_BENGALI_VOICE = {
    0: "হ্যালো",
    1: "ধন্যবাদ",
    2: "দুঃখিত", 
    3: "হ্যাঁ",
    4: "আমি", 
    5: "তোমাকে",
   
    
}

# ============================================================
# DATA COLLECTION SETTINGS
# ============================================================
DATA_DIR = "./data"
DATASET_SIZE = 210           # 50 for quick tests; use 200+ for better accuracy
CAMERA_INDEX = 0            # Usually 0 (default webcam)
COLLECTION_DELAY = 0.05     # Delay between captured frames (seconds)
# Seconds to wait after you press Q (get into pose); 0 disables
PRE_CAPTURE_DELAY_SEC = 3.0

# ============================================================
# MODEL SETTINGS
# ============================================================
MODEL_PATH = "./model.pickle"
DATASET_PATH = "./data.pickle"
TEST_SIZE = 0.2             # 20% of data for testing
RANDOM_STATE = 42

# ============================================================
# 2-HAND DETECTION SETTINGS
# ============================================================
MAX_HANDS = 2               # Detect at most 2 hands
MIN_DETECTION_CONFIDENCE = 0.7
MIN_TRACKING_CONFIDENCE = 0.5

# 21 landmarks per hand, x and y each -> 42 features per hand
# 84 features for 2 hands (zero-padded if a hand is missing)
FEATURES_PER_HAND = 42
TOTAL_FEATURES = FEATURES_PER_HAND * MAX_HANDS  # 84

# ============================================================
# REAL-TIME DETECTION SETTINGS
# ============================================================
PREDICTION_CONFIDENCE_THRESHOLD = 0.6   # Show prediction when confidence is above 60%
# Minimum seconds between successive voice lines when switching to a NEW sign (reduces jitter).
# The same pose is NOT re-spoken while held; detection resets speaking after the hand/features drop (no pose).
SPEAK_MIN_INTERVAL_SEC = 0.35
SENTENCE_RESET_TIME = 5.0                # Clear sentence after 5 seconds idle

# ============================================================
# VOICE SETTINGS
# ============================================================
VOICE_RATE = 200            # Speech rate (default 200)
VOICE_VOLUME = 1.0          # 0.0 - 1.0

# Bangla mode: HUD uses SIGNS_BENGALI_ROMAN; speech uses SIGNS_BENGALI_VOICE
USE_BENGALI = True

# --- Offline: Windows SAPI5 (pyttsx3) ---
# If empty, auto-pick a Bengali voice. List IDs: py -c "from voice_helpers import print_installed_voices; print_installed_voices()"
CUSTOM_BENGALI_VOICE_ID = ""

# --- Online: Microsoft Edge neural Bengali (natural) ---
# If True, try Edge TTS first in Bengali mode; fall back to pyttsx3 on failure
USE_EDGE_BENGALI_TTS = True
EDGE_BENGALI_VOICE = "bn-BD-NabanitaNeural"  # Alternatives: bn-BD-PradeepNeural, bn-IN-BashkarNeural

# ============================================================
# UI SETTINGS
# ============================================================
WINDOW_NAME = "Sign Language Recognition - 2 Hands"
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720

# Colors (BGR format for OpenCV)
COLOR_GREEN = (0, 255, 0)
COLOR_RED = (0, 0, 255)
COLOR_BLUE = (255, 0, 0)
COLOR_WHITE = (255, 255, 255)
COLOR_YELLOW = (0, 255, 255)
COLOR_BLACK = (0, 0, 0)


def get_sign_name(class_id, bengali=False, *, for_voice: bool = False):
    """
    Human-readable label for class id.

    Bengali UI (default): roman / Banglish strings (readable on webcam overlay).
    for_voice=True: Bangla Unicode for neural / BN TTS engines.
    """
    try:
        cid = int(class_id)
    except (ValueError, TypeError):
        return "Unknown"
    if bengali:
        if for_voice:
            return SIGNS_BENGALI_VOICE.get(cid, "Unknown")
        return SIGNS_BENGALI_ROMAN.get(cid, "Unknown")
    return SIGNS.get(cid, "Unknown")


def ensure_data_dir():
    """Create the data directory and per-class folders if missing."""
    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR)
    for class_id in SIGNS.keys():
        class_dir = os.path.join(DATA_DIR, str(class_id))
        if not os.path.exists(class_dir):
            os.makedirs(class_dir)
