"""
Text-to-speech helpers (Bengali / English).
- pyttsx3: Windows SAPI5 (offline) — install a Bengali voice on the system if needed
- edge-tts (optional): Microsoft neural Bengali (online)
"""

from __future__ import annotations

import asyncio
import os
import tempfile


def _voice_text(v) -> str:
    parts = []
    if getattr(v, "id", None):
        parts.append(str(v.id))
    if getattr(v, "name", None):
        parts.append(str(v.name))
    if getattr(v, "languages", None):
        try:
            for lang in v.languages:
                parts.append(str(lang))
        except TypeError:
            parts.append(str(v.languages))
    return " ".join(parts).lower()


def find_bengali_voice_id(engine) -> str | None:
    """Pick a Bengali/Bangladesh-matching pyttsx3 voice id from the engine."""
    voices = engine.getProperty("voices") or []
    hints = (
        "bengali",
        "bangla",
        "bangladesh",
        "bn-bd",
        "bn-in",
        "bn_in",
        "bn_bd",
        "sobhana",
        "pradeep",
    )
    best = None
    for v in voices:
        hay = _voice_text(v)
        if any(h in hay for h in hints):
            vid = getattr(v, "id", None)
            if vid:
                best = vid
                if "bn-bd" in hay or "bangladesh" in hay:
                    return vid
    return best


def find_english_voice_id(engine) -> str | None:
    voices = engine.getProperty("voices") or []
    for v in voices:
        hay = _voice_text(v)
        if "english" in hay or "en-us" in hay or "en-gb" in hay:
            vid = getattr(v, "id", None)
            if vid:
                return vid
    if voices and getattr(voices[0], "id", None):
        return voices[0].id
    return None


def apply_pyttsx3_voice(engine, bengali: bool, custom_bengali_id: str | None) -> str:
    """Set pyttsx3 voice; returns a short description of the chosen voice."""
    if bengali and custom_bengali_id and custom_bengali_id.strip():
        try:
            engine.setProperty("voice", custom_bengali_id.strip())
            return f"custom: {custom_bengali_id[:60]}..."
        except Exception:
            pass

    if bengali:
        bid = find_bengali_voice_id(engine)
        if bid:
            engine.setProperty("voice", bid)
            return f"bengali: {bid[:80]}..."
        voices = engine.getProperty("voices") or []
        if voices and getattr(voices[0], "id", None):
            engine.setProperty("voice", voices[0].id)
            return f"fallback (no BN voice): {voices[0].id[:80]}..."
        return "no voice"

    eid = find_english_voice_id(engine)
    if eid:
        engine.setProperty("voice", eid)
        return f"english: {eid[:80]}..."
    voices = engine.getProperty("voices") or []
    if voices and getattr(voices[0], "id", None):
        engine.setProperty("voice", voices[0].id)
        return f"default: {voices[0].id[:80]}..."
    return "no voice"


def print_installed_voices():
    """Print available system TTS voices (debugging)."""
    try:
        import pyttsx3

        engine = pyttsx3.init()
        voices = engine.getProperty("voices") or []
        print("\n[System TTS voices available]")
        for i, v in enumerate(voices):
            name = getattr(v, "name", "?")
            vid = getattr(v, "id", "?")
            print(f"  [{i}] {name}")
            print(f"      id: {vid}")
    except Exception as e:
        print(f"[voices] Failed to list voices: {e}")


async def _edge_save_mp3(text: str, voice: str, path: str) -> None:
    import edge_tts

    communicate = edge_tts.Communicate(text, voice)
    await communicate.save(path)


def _play_mp3_windows_mci(abs_path: str) -> bool:
    """Play MP3 via MCI on Windows (no extra packages)."""
    try:
        from ctypes import windll

        alias = "mp3_sl_bn"
        p = os.path.normpath(abs_path)
        windll.winmm.mciSendStringW(f"close {alias}", None, 0, None)
        if (
            windll.winmm.mciSendStringW(
                f'open "{p}" type MPEGVideo alias {alias}',
                None,
                0,
                None,
            )
            != 0
        ):
            return False
        windll.winmm.mciSendStringW(f"play {alias} wait", None, 0, None)
        windll.winmm.mciSendStringW(f"close {alias}", None, 0, None)
        return True
    except Exception:
        return False


def _play_mp3_generic(abs_path: str) -> bool:
    if os.name == "nt":
        return _play_mp3_windows_mci(abs_path)
    try:
        import subprocess

        for cmd in ("ffplay", "mpv"):
            import shutil

            exe = shutil.which(cmd)
            if exe:
                subprocess.run(
                    [exe, "-nodisp", "-autoexit", abs_path],
                    check=False,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                return True
    except Exception:
        pass

    try:
        from playsound import playsound  # noqa: WPS433

        playsound(abs_path)
        return True
    except Exception:
        return False


def speak_edge_bengali(text: str, voice_name: str) -> bool:
    """
    Neural Bengali TTS via Edge (needs internet). Returns True on success.

    On Windows, plays the temporary MP3 with ctypes MCI (no playsound/pygame).
    """
    try:
        import edge_tts  # noqa: F401 — optional dependency
    except ImportError:
        return False

    path = None
    try:
        fd, path = tempfile.mkstemp(suffix=".mp3", prefix="signtts_")
        os.close(fd)
        asyncio.run(_edge_save_mp3(text, voice_name, path))
        fp = os.path.abspath(path)
        return _play_mp3_generic(fp)
    except Exception:
        return False
    finally:
        if path and os.path.isfile(path):
            try:
                os.remove(path)
            except OSError:
                pass
