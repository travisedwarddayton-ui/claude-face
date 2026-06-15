"""Orchestrator: the dialog turn as a LangGraph state machine, wrapped around
the realtime media services (ears, face, voice, brain).

  perceive  -> orb thinks while the brain works
  respond   -> consume streamed sentences; per sentence: classify affect,
               set the orb's mood, speak it (mouth driven by audio)
  settle    -> orb returns to a calm listening state

Mic is muted while speaking (echo-safe). The ears feed transcripts in; a single
worker runs one turn at a time so turns never overlap.
"""
from __future__ import annotations

import queue
import threading
from typing import TypedDict

from langgraph.graph import StateGraph, START, END
from rich.console import Console

from .affect import Affect
from .brain import Brain
from .config import Config
from .ears import Ears
from .face import OrbFace
from .voice import Voice

console = Console()


class TurnState(TypedDict):
    transcript: str
    interrupted: bool
    idx: int


class Orchestrator:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.voice = Voice(cfg.voice)
        self.is_wizard = cfg.render.scene == "wizard"
        if self.is_wizard:
            from .talkinghead import TalkingHeadSpeaker, NoOpFace
            self.face = NoOpFace()
            self.speaker = TalkingHeadSpeaker(self.voice)   # talks to Ditto service
        elif cfg.render.scene == "lotr":
            from .scene_lotr import PalantirFace
            self.face = PalantirFace(cfg)
            self.speaker = None
        else:
            self.face = OrbFace(cfg)
            self.speaker = None
        self.affect = Affect()
        from .vision import Vision
        self.vision = Vision(cfg.vision) if cfg.vision.enabled else None
        self.brain = Brain(cfg.brain, on_sentence=self._on_sentence,
                           on_turn_done=self._on_turn_done)
        self.ears = Ears(cfg.ears, on_final=self._on_final,
                         on_speech_start=self._on_speech_start)

        self._sentences: queue.Queue = queue.Queue()
        self._turns: queue.Queue[str] = queue.Queue()
        self._interrupt = False
        self._speaking = False
        self._ask_count = 0
        self._stop = threading.Event()
        self.graph = self._build_graph()

    # ---------------- event callbacks ----------------
    def _on_speech_start(self):
        if self._speaking and self.cfg.ears.barge_in:
            self._interrupt = True            # cut her off
            console.print("[yellow]⏹  (interrupted)[/]")
        self.face.set_logical_state("listening")

    def _on_final(self, text: str):
        console.print(f"[bold cyan]You:[/] {text}")
        self._turns.put(text)

    def _on_sentence(self, idx: int, sent: str):
        self._sentences.put((idx, sent))

    def _on_turn_done(self, idx: int):
        self._sentences.put((idx, None))   # sentinel for reply `idx`

    # ---------------- graph nodes ----------------
    def _perceive(self, state: TurnState) -> TurnState:
        self.face.set_logical_state("thinking")
        self.face.set_emotion("thinking")
        state["idx"] = self._ask_count
        self._ask_count += 1
        images = self.vision.capture() if self.vision else []
        if images:
            console.print(f"[dim]👁  sees: {', '.join(i['label'] for i in images)}[/]")
        self.brain.ask(state["transcript"], images=images)
        return state

    def _respond(self, state: TurnState) -> TurnState:
        my = state["idx"]
        if not self.cfg.ears.barge_in:
            self.ears.set_enabled(False)         # echo-safe mode: can't be interrupted
        self._interrupt = False
        self._speaking = True
        self.face.set_logical_state("speaking")
        while True:
            try:
                idx, sent = self._sentences.get(timeout=30)
            except queue.Empty:
                break
            if idx < my:                         # leftover from an interrupted reply
                continue
            if sent is None:                     # this reply finished
                break
            if self._interrupt:
                state["interrupted"] = True
                break
            label, score = self.affect.classify(sent)
            self.face.set_emotion(label, intensity=min(1.0, 0.5 + score / 2))
            console.print(f"[bold magenta]Wizard[/] ([dim]{label}[/]): {sent}")
            stop = lambda: self._interrupt or self._stop.is_set()
            if self.is_wizard:
                ok = self.speaker.speak(sent, should_stop=stop)
            else:
                ok = self.voice.speak(sent, on_amplitude=self.face.set_mouth, should_stop=stop)
            if not ok:
                state["interrupted"] = True
                break
        self._speaking = False
        return state

    def _settle(self, state: TurnState) -> TurnState:
        self.face.set_mouth(0.0)
        self.face.set_emotion("neutral")
        self.face.set_logical_state("listening")
        self.ears.set_enabled(True)
        return state

    def _build_graph(self):
        g = StateGraph(TurnState)
        g.add_node("perceive", self._perceive)
        g.add_node("respond", self._respond)
        g.add_node("settle", self._settle)
        g.add_edge(START, "perceive")
        g.add_edge("perceive", "respond")
        g.add_edge("respond", "settle")
        g.add_edge("settle", END)
        return g.compile()

    # ---------------- worker ----------------
    def _turn_worker(self):
        while not self._stop.is_set():
            try:
                transcript = self._turns.get(timeout=0.3)
            except queue.Empty:
                continue
            self.graph.invoke({"transcript": transcript, "interrupted": False})

    def say(self, text: str):
        """Make the orb speak a line directly (e.g. startup greeting)."""
        label, score = self.affect.classify(text)
        self.face.set_logical_state("speaking")
        self.face.set_emotion(label, intensity=min(1.0, 0.5 + score / 2))
        if not self.cfg.ears.barge_in:
            self.ears.set_enabled(False)
        self._interrupt = False
        self._speaking = True
        stop = lambda: self._interrupt or self._stop.is_set()
        if self.is_wizard:
            self.speaker.speak(text, should_stop=stop)
        else:
            self.voice.speak(text, on_amplitude=self.face.set_mouth, should_stop=stop)
        self._speaking = False
        self._settle({"transcript": "", "interrupted": False, "idx": -1})

    # ---------------- lifecycle ----------------
    def run(self, greeting: str | None = None):
        threading.Thread(target=self.face.run, daemon=True).start()
        if self.is_wizard:
            if self.speaker.health():
                console.print("[green]● Ditto wizard service connected[/]")
            else:
                console.print("[red]✗ Ditto service not reachable on :8400 — "
                              "start ditto_service.py first[/]")
        self.brain.start()
        threading.Thread(target=self.ears.run, daemon=True).start()
        threading.Thread(target=self._turn_worker, daemon=True).start()
        console.print("[green]● claude-face live[/] — avatar on "
                      f"{self.cfg.render.vcam_device}. Talk to me. Ctrl-C to quit.")
        if greeting:
            self.say(greeting)
        try:
            self._stop.wait()
        except KeyboardInterrupt:
            pass
        finally:
            self.shutdown()

    def shutdown(self):
        self._stop.set()
        self.face.stop()
        self.brain.stop()
        self.ears.stop()
