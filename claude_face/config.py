"""Central configuration. Everything tunable lives here, not in logic.

Expression presets are DATA (a dict), not branches in code — so new moods are
added without touching the renderer. Keeps the engine general.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class RenderCfg:
    width: int = 1280
    height: int = 960          # 4:3 — matches a v4l2loopback ladder size so OBS locks on
    fps: int = 30
    scene: str = "orb"             # "orb" (glowing blob) or "lotr" (palantir + wizard)
    vcam_device: str = "/dev/video10"
    # base orb palette (ocean + gold brand). hue shifts with valence at runtime.
    base_hue: float = 0.55          # teal/ocean
    glow_strength: float = 1.0


@dataclass
class EarsCfg:
    sample_rate: int = 16000
    block_ms: int = 32              # mic block size
    vad_threshold: float = 0.5      # silero speech probability
    silence_ms: int = 700          # trailing silence to end an utterance
    min_speech_ms: int = 300        # ignore blips shorter than this
    whisper_model: str = "small.en" # faster-whisper model
    whisper_compute: str = "float16"
    device_index: int | None = None # None = system default input
    barge_in: bool = True           # let the user interrupt the orb mid-sentence
    barge_in_debounce_ms: int = 160 # sustained speech before we count it as interrupt


@dataclass
class VoiceCfg:
    voice: str = "bm_george"        # deep British male — wizardly; swappable
    speed: float = 0.95             # slightly slower for gravitas
    sample_rate: int = 24000        # Kokoro native


@dataclass
class VisionCfg:
    enabled: bool = True
    pw: str = "REDACTED_OBS_PASSWORD"    # OBS websocket pw, for obs-source cameras
    # (label, kind, target) — kind "v4l2" device path or "obs" source name
    # Insta360 is dedicated to the avatar (held open); Cam Link is OBS's.
    cameras: list = field(default_factory=lambda: [
        ("the camera facing you", "v4l2", "/dev/video2"),     # Insta360 (dedicated)
    ])


@dataclass
class BrainCfg:
    # We run *Claude Code itself* headless as the brain — no separate API call.
    cmd: list[str] = field(default_factory=lambda: [
        "claude", "-p",
        "--input-format", "stream-json",
        "--output-format", "stream-json",
        "--verbose",
        # full toolset, auto-approved (headless = no human to click "allow")
        "--permission-mode", "bypassPermissions",
    ])
    system_nudge: str = (
        "You are speaking out loud through a voice avatar with a full toolset "
        "(bash, files, web, MCP). Keep spoken replies SHORT — usually one or two "
        "sentences — unless explicitly asked to elaborate. The user can interrupt "
        "you, so get to the point fast. No markdown/lists/code blocks (it's read "
        "aloud). When a request needs tools, say briefly what you're doing, do it, "
        "then say the result in plain language. You can SEE through the user's "
        "cameras — live frames are attached to their messages showing what each "
        "camera sees right now; use them naturally, don't narrate that you got an image."
    )


# Emotion -> orb expression parameters. Pure data; the shader just renders these.
# Keys map onto the 7 labels from the emotion classifier (+ engine-only states).
# eye_open: 1=wide, 0.4=relaxed/squint ; mouth_curve: +smile / -frown ;
# brow: raise ; hue_shift: relative to base ; pulse: liveliness.
# hue_shift is added to base_hue (0.55 teal) then wrapped. Targets:
#  joy->gold(0.13) anger->red(0.0) sad->deep-blue(0.62) fear->violet(0.75)
#  disgust->green(0.30) thinking->indigo(0.70) curious->bright-teal(0.45)
EMOTION_PRESETS: dict[str, dict[str, float]] = {
    "neutral":  dict(eye_open=0.85, mouth_curve=0.12, brow=0.0,  hue_shift=0.00, pulse=0.5),
    "joy":      dict(eye_open=0.70, mouth_curve=0.85, brow=0.2,  hue_shift=-0.42, pulse=0.9),
    "surprise": dict(eye_open=1.00, mouth_curve=0.20, brow=0.7,  hue_shift=0.00, pulse=0.8),
    "sadness":  dict(eye_open=0.55, mouth_curve=-0.55, brow=-0.3, hue_shift=0.07, pulse=0.3),
    "anger":    dict(eye_open=0.80, mouth_curve=-0.45, brow=-0.5, hue_shift=-0.55, pulse=0.7),
    "fear":     dict(eye_open=1.00, mouth_curve=-0.20, brow=0.6,  hue_shift=0.20, pulse=0.8),
    "disgust":  dict(eye_open=0.65, mouth_curve=-0.35, brow=-0.2, hue_shift=-0.25, pulse=0.4),
    # engine-only affective states (not from classifier)
    "thinking": dict(eye_open=0.65, mouth_curve=0.05, brow=0.25, hue_shift=0.15, pulse=0.4),
    "curious":  dict(eye_open=0.95, mouth_curve=0.30, brow=0.55, hue_shift=-0.10, pulse=0.7),
}


@dataclass
class Config:
    render: RenderCfg = field(default_factory=RenderCfg)
    ears: EarsCfg = field(default_factory=EarsCfg)
    voice: VoiceCfg = field(default_factory=VoiceCfg)
    brain: BrainCfg = field(default_factory=BrainCfg)
    vision: VisionCfg = field(default_factory=VisionCfg)
