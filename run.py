#!/usr/bin/env python
"""Entry point. Brings the orb to life and starts the voice conversation loop.

  python run.py                 # full loop: see + hear + talk
  python run.py --no-greeting   # skip the startup hello
"""
import argparse

from claude_face.config import Config
from claude_face.orchestrator import Orchestrator


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-greeting", action="store_true")
    ap.add_argument("--mic", type=int, default=None, help="input device index")
    ap.add_argument("--voice", type=str, default=None, help="Kokoro voice name")
    ap.add_argument("--scene", type=str, default=None, choices=["orb", "lotr", "wizard"],
                    help="avatar scene")
    args = ap.parse_args()

    cfg = Config()
    if args.mic is not None:
        cfg.ears.device_index = args.mic
    if args.voice:
        cfg.voice.voice = args.voice
    if args.scene:
        cfg.render.scene = args.scene

    orch = Orchestrator(cfg)
    greeting = None if args.no_greeting else (
        "Hey Travis — I've got a face now. Can you see me? Talk to me whenever you're ready.")
    orch.run(greeting=greeting)


if __name__ == "__main__":
    main()
