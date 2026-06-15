# claude-face

A realtime **glowing-orb avatar + voice loop** for Claude Code. You talk, it
hears you, *Claude Code itself* answers, and a living orb on your OBS virtual
camera emotes + lip-syncs the reply in real time.

```
  mic ─► ears(VAD+Whisper) ─► brain(Claude Code headless) ─► sentences
                                                               │
                              face(orb→/dev/video10) ◄── affect+voice(Kokoro)
```

The mind is **Claude Code run headless** (`claude --input-format stream-json
--output-format stream-json`) — not a separate API call. Everything else is
local on the 4090: Silero VAD + faster-whisper (ears), Kokoro (voice), a small
emotion classifier (affect), a moderngl shader orb pushed to v4l2loopback (face).

## Run

```bash
cd /mnt/projects/dev/claude-face
source .venv/bin/activate
python run.py                 # full loop
python run.py --mic 5         # pick a specific input device index
python run.py --voice af_bella # swap the voice
python run.py --no-greeting
```

**To see the orb:** it streams to `/dev/video10`. Either
- add a *Video Capture Device (V4L2)* → `/dev/video10` source in OBS, or
- preview directly: `ffplay -f v4l2 /dev/video10`

> Don't also start OBS's *own* Virtual Camera — it targets the same loopback
> device and they'll fight over it. This app writes to it directly.

## Architecture (modular by design — every piece is swappable)

| Module | Role | Stack |
|---|---|---|
| `ears.py` | mic → VAD endpoint → transcript | sounddevice · silero-vad · faster-whisper |
| `brain.py` | transcript → Claude, streamed sentences | `claude` headless stream-json |
| `affect.py` | reply line → emotion label | distilroberta emotion classifier |
| `voice.py` | text → warm speech + lip-sync amplitude | Kokoro |
| `face.py` | orb render: idle life + emote + lip-sync | moderngl → pyvirtualcam |
| `orchestrator.py` | dialog-turn state machine | LangGraph (perceive→respond→settle) |

Moods are **data** (`config.EMOTION_PRESETS`), not branches — add a mood without
touching the renderer.

## Knobs (`config.py`)
- `RenderCfg`: resolution/fps, vcam device, base hue, glow
- `EarsCfg`: VAD threshold, silence/min-speech timing, whisper model
- `VoiceCfg`: voice name, speed
- `EMOTION_PRESETS`: per-mood eye/mouth/brow/hue/pulse

## Known v1 limits
- Mic is **muted while the orb speaks** (echo-safe). Barge-in (interrupting it
  mid-sentence) needs headphones + acoustic echo cancellation — not wired yet.
- Lip-sync is **amplitude-driven** (mouth opens with loudness), not phoneme
  visemes — plenty convincing for an abstract orb.
