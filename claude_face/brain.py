"""Brain: a persistent Claude Code process in stream-json mode.

This is the key design choice — the avatar's mind is *Claude Code itself*, run
headless, not a separate API call. We feed transcripts in as user messages and
stream assistant text out sentence-by-sentence so the voice can start talking
before the whole reply is finished.
"""
from __future__ import annotations

import json
import re
import subprocess
import threading
from collections.abc import Callable

from .config import BrainCfg

_SENT_END = re.compile(r"(.+?[.!?…]+[\"')\]]*\s+)", re.S)


class Brain:
    def __init__(self, cfg: BrainCfg,
                 on_sentence: Callable[[int, str], None],
                 on_turn_done: Callable[[int], None] | None = None):
        self.cfg = cfg
        self.on_sentence = on_sentence
        self.on_turn_done = on_turn_done or (lambda i: None)
        self.proc: subprocess.Popen | None = None
        self._buf = ""
        self._streamed = False    # did we emit via deltas this turn?
        self._out_turn = 0        # which reply index the brain is emitting

    def start(self):
        cmd = list(self.cfg.cmd) + [
            "--include-partial-messages",
            "--append-system-prompt", self.cfg.system_nudge,
        ]
        self.proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, text=True, bufsize=1)
        threading.Thread(target=self._reader, daemon=True).start()

    def ask(self, text: str, images: list[dict] | None = None):
        """Send a user utterance to the brain, optionally with camera frames.
        images: [{"label": str, "b64": <jpeg base64>}]."""
        assert self.proc and self.proc.stdin
        content: list = [{"type": "text", "text": text}]
        for img in images or []:
            content.append({"type": "text", "text": f"[live view from {img['label']}]"})
            content.append({"type": "image", "source": {
                "type": "base64", "media_type": "image/jpeg", "data": img["b64"]}})
        msg = {"type": "user", "message": {"role": "user", "content": content}}
        self.proc.stdin.write(json.dumps(msg) + "\n")
        self.proc.stdin.flush()

    def _flush_sentences(self, final: bool = False):
        while True:
            m = _SENT_END.match(self._buf)
            if not m:
                break
            sent = m.group(1).strip()
            self._buf = self._buf[m.end():]
            if sent:
                self.on_sentence(self._out_turn, sent)
        if final and self._buf.strip():
            self.on_sentence(self._out_turn, self._buf.strip())
            self._buf = ""

    def _reader(self):
        assert self.proc and self.proc.stdout
        for line in self.proc.stdout:
            line = line.strip()
            if not line:
                continue
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            t = ev.get("type")

            if t == "stream_event":
                e = ev.get("event", {})
                if e.get("type") == "content_block_delta":
                    d = e.get("delta", {})
                    if d.get("type") == "text_delta":
                        self._buf += d.get("text", "")
                        self._streamed = True
                        self._flush_sentences()

            elif t == "assistant" and not self._streamed:
                # fallback: no deltas seen, take the whole message text
                for blk in ev.get("message", {}).get("content", []):
                    if blk.get("type") == "text":
                        self._buf += blk["text"]
                self._flush_sentences()

            elif t == "result":
                self._flush_sentences(final=True)
                self.on_turn_done(self._out_turn)
                self._out_turn += 1
                self._streamed = False

    def stop(self):
        if self.proc:
            try:
                self.proc.stdin.close()
            except Exception:
                pass
            self.proc.terminate()
