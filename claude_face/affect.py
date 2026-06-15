"""Affect: map a line of my reply -> an emotion label the orb can wear.

A small local classifier (no rules, no per-domain hardcoding) so it generalizes
to anything I might say. Labels line up 1:1 with config.EMOTION_PRESETS.
"""
from __future__ import annotations


class Affect:
    MODEL = "j-hartmann/emotion-english-distilroberta-base"

    def __init__(self):
        from transformers import pipeline
        import torch
        self.clf = pipeline("text-classification", model=self.MODEL,
                            top_k=1, device=0 if torch.cuda.is_available() else -1)

    def classify(self, text: str) -> tuple[str, float]:
        """Returns (label, confidence). Labels: anger/disgust/fear/joy/
        neutral/sadness/surprise."""
        if not text.strip():
            return "neutral", 1.0
        out = self.clf(text[:512])[0]
        top = out[0] if isinstance(out, list) else out
        return top["label"], float(top["score"])
