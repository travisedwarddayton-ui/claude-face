"""The face: a glowing orb rendered on the GPU (moderngl, headless EGL) and
pushed to a v4l2loopback virtual camera.

The shader is *general*: it draws whatever expression parameters it's handed.
All mood->parameter mapping lives in config.EMOTION_PRESETS (data). The renderer
owns only the living-ness: breathing, blinking, saccades, smoothing.
"""
from __future__ import annotations

import math
import random
import threading
import time

import numpy as np

from .config import Config, EMOTION_PRESETS

VERT = """
#version 330
in vec2 in_pos;
out vec2 uv;
void main() {
    uv = in_pos * 0.5 + 0.5;
    gl_Position = vec4(in_pos, 0.0, 1.0);
}
"""

FRAG = """
#version 330
in vec2 uv;
out vec4 frag;

uniform vec2  u_res;
uniform float u_time;
uniform float u_hue;        // final hue (0..1)
uniform float u_pulse;      // liveliness 0..1
uniform float u_breath;     // breathing scale offset
uniform float u_eye_open;   // 0 closed .. 1 wide
uniform float u_eye_curve;  // squint-from-smile 0..1
uniform float u_brow;       // -1..1 brow raise
uniform float u_mouth_open; // 0..1 jaw drop (audio)
uniform float u_mouth_curve;// -1 frown .. +1 smile
uniform vec2  u_gaze;       // pupil offset
uniform float u_glow;       // glow strength

vec3 hsv2rgb(vec3 c){
    vec4 K = vec4(1.0, 2.0/3.0, 1.0/3.0, 3.0);
    vec3 p = abs(fract(c.xxx + K.xyz) * 6.0 - K.www);
    return c.z * mix(K.xxx, clamp(p - K.xxx, 0.0, 1.0), c.y);
}

float sdCircle(vec2 p, float r){ return length(p) - r; }

// soft dark feature carved into the orb
float feature(float d, float soft){ return 1.0 - smoothstep(0.0, soft, d); }

void main(){
    vec2 p = (uv * u_res - 0.5 * u_res) / u_res.y;  // aspect-correct, +y = up

    float R = 0.30 + u_breath;                       // orb radius (breathes)
    float d = sdCircle(p, R);

    // ---- orb body: radial gradient + rim ----
    float body = smoothstep(0.004, -0.02, d);        // filled disc, soft edge
    float radial = 1.0 - clamp(length(p) / R, 0.0, 1.0);
    float bright = 0.35 + 0.75 * radial;             // brighter toward center
    bright *= (0.92 + 0.08 * sin(u_time * 1.7));     // gentle shimmer

    vec3 col = hsv2rgb(vec3(u_hue, 0.72, bright));

    // bright inner rim for depth
    float rim = smoothstep(0.02, 0.0, abs(d + 0.012));
    col += rim * 0.25 * hsv2rgb(vec3(u_hue + 0.04, 0.4, 1.0));

    // ---- glow / bloom around the orb ----
    float glow = exp(-max(d, 0.0) * 6.0) * (0.6 + 0.6 * u_pulse) * u_glow;
    vec3 glowcol = hsv2rgb(vec3(u_hue, 0.85, 1.0)) * glow;

    // ============ FACE FEATURES (dark, carved into body) ============
    float feat = 0.0;
    float eyeY = 0.075;
    float eyeX = 0.105;

    // eyes: ellipse, height scaled by eye_open (blink). squint lifts the bottom.
    for (int s = -1; s <= 1; s += 2){
        vec2 e = p - vec2(float(s) * eyeX, eyeY);
        e -= u_gaze * 0.012;                          // gaze drift
        float oh = mix(0.006, 0.052, u_eye_open);     // eye half-height
        float curve = u_eye_curve * 0.030 * (1.0 - smoothstep(0.0,0.06,abs(e.x)));
        vec2 eg = vec2(e.x / 0.045, (e.y + curve) / oh);
        feat = max(feat, feature(length(eg) - 1.0, 0.10));
    }

    // brow: short thin arcs above the eyes (mainly for surprise/curious)
    for (int s = -1; s <= 1; s += 2){
        vec2 b = p - vec2(float(s) * eyeX, eyeY + 0.080 + u_brow * 0.025);
        vec2 bg = vec2(b.x / 0.048, b.y / 0.008);
        float br = feature(length(bg) - 1.0, 0.12);
        feat = max(feat, br * smoothstep(0.1, 0.7, u_brow));
    }

    // mouth: curved baseline (smile/frown) opened vertically by audio.
    // +mouth_curve => corners up (smile); audio drops the jaw.
    {
        vec2 m = p - vec2(0.0, -0.13);
        float baseline = -u_mouth_curve * 0.9 * (m.x * m.x);  // parabola
        float mh = mix(0.006, 0.075, u_mouth_open);          // opening
        vec2 mg = vec2(m.x / 0.11, (m.y + baseline) / mh);
        feat = max(feat, feature(length(mg) - 1.0, 0.10));
    }

    // carve features: darken + subtle inner glow rim on the cutout
    col = mix(col, col * 0.10, feat * body);
    col += feat * body * 0.12 * hsv2rgb(vec3(u_hue + 0.02, 0.5, 1.0));

    col = col * body + glowcol;

    // vignette + tone
    float vig = 1.0 - 0.5 * pow(length(uv - 0.5) * 1.3, 2.0);
    col *= vig;
    col = pow(col, vec3(0.95));                       // slight lift

    frag = vec4(clamp(col, 0.0, 1.0), 1.0);
}
"""


def _approach(cur: float, tgt: float, dt: float, tau: float) -> float:
    return cur + (tgt - cur) * (1.0 - math.exp(-dt / max(tau, 1e-4)))


class OrbFace:
    """Owns the render loop. Thread-safe setters for the orchestrator to poke."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.r = cfg.render
        self._lock = threading.Lock()

        # smoothed parameter state (current) and targets
        self.p = dict(eye_open=0.85, eye_curve=0.0, brow=0.0, mouth_curve=0.1,
                      mouth_open=0.0, hue=cfg.render.base_hue, pulse=0.5)
        self.t = dict(self.p)                       # targets
        self.logical = "idle"
        self._mouth_target = 0.0

        # living-ness state
        self._blink = 1.0                           # 1 open, 0 closed
        self._next_blink = 2.0
        self._gaze = np.zeros(2)
        self._gaze_target = np.zeros(2)
        self._next_saccade = 1.0

        self._stop = threading.Event()
        self._ctx = None

    # ---------- public, thread-safe API ----------
    def set_emotion(self, name: str, intensity: float = 1.0):
        preset = EMOTION_PRESETS.get(name, EMOTION_PRESETS["neutral"])
        with self._lock:
            self.t["eye_open"] = preset["eye_open"]
            self.t["eye_curve"] = max(0.0, preset["mouth_curve"]) * 0.5 * intensity
            self.t["brow"] = preset["brow"] * intensity
            self.t["mouth_curve"] = preset["mouth_curve"] * intensity
            self.t["hue"] = (self.r.base_hue + preset["hue_shift"] * intensity) % 1.0
            self.t["pulse"] = preset["pulse"]

    def set_logical_state(self, state: str):
        with self._lock:
            self.logical = state

    def set_mouth(self, level: float):
        # audio amplitude 0..1 -> jaw drop target
        with self._lock:
            self._mouth_target = float(np.clip(level, 0.0, 1.0))

    def stop(self):
        self._stop.set()

    # ---------- internals ----------
    def _init_gl(self):
        import moderngl
        self._ctx = moderngl.create_standalone_context()
        ctx = self._ctx
        self.prog = ctx.program(vertex_shader=VERT, fragment_shader=FRAG)
        quad = np.array([-1, -1, 3, -1, -1, 3], dtype="f4")   # big triangle
        self.vbo = ctx.buffer(quad.tobytes())
        self.vao = ctx.simple_vertex_array(self.prog, self.vbo, "in_pos")
        self.tex = ctx.texture((self.r.width, self.r.height), 3)
        self.fbo = ctx.framebuffer(color_attachments=[self.tex])
        self.prog["u_res"].value = (float(self.r.width), float(self.r.height))
        self.prog["u_glow"].value = self.r.glow_strength

    def _update(self, dt: float, now: float):
        with self._lock:
            tgt = dict(self.t)
            logical = self.logical
            mouth_tgt = self._mouth_target

        # smooth params toward targets
        for k, tau in (("eye_open", .12), ("eye_curve", .15), ("brow", .18),
                       ("mouth_curve", .18), ("hue", .35), ("pulse", .4)):
            self.p[k] = _approach(self.p[k], tgt[k], dt, tau)
        self.p["mouth_open"] = _approach(self.p["mouth_open"], mouth_tgt, dt, .045)

        # breathing
        self._breath = 0.012 * math.sin(now * 1.1)

        # blink schedule
        self._next_blink -= dt
        if self._next_blink <= 0 and self._blink >= 0.99:
            self._blink = 0.0
            self._next_blink = random.uniform(2.2, 6.0)
        # quick re-open
        self._blink = min(1.0, self._blink + dt / 0.10)

        # saccades / gaze
        self._next_saccade -= dt
        if self._next_saccade <= 0:
            if logical == "thinking":
                self._gaze_target = np.array([random.uniform(-.6, .6), random.uniform(.4, 1.0)])
            elif logical == "listening":
                self._gaze_target = np.array([random.uniform(-.15, .15), random.uniform(-.1, .1)])
            else:
                self._gaze_target = np.array([random.uniform(-.5, .5), random.uniform(-.4, .4)])
            self._next_saccade = random.uniform(0.7, 2.4)
        self._gaze += (self._gaze_target - self._gaze) * min(1.0, dt / 0.08)

    def _draw(self, now: float):
        self.fbo.use()
        self._ctx.clear(0.02, 0.02, 0.035)
        u = self.prog
        u["u_time"].value = now
        u["u_hue"].value = self.p["hue"]
        u["u_pulse"].value = self.p["pulse"]
        u["u_breath"].value = self._breath
        u["u_eye_open"].value = self.p["eye_open"] * self._blink
        u["u_eye_curve"].value = self.p["eye_curve"]
        u["u_brow"].value = self.p["brow"]
        u["u_mouth_open"].value = self.p["mouth_open"]
        u["u_mouth_curve"].value = self.p["mouth_curve"]
        u["u_gaze"].value = (float(self._gaze[0]), float(self._gaze[1]))
        self.vao.render()
        data = self.fbo.read(components=3)
        frame = np.frombuffer(data, dtype=np.uint8).reshape(self.r.height, self.r.width, 3)
        return np.flipud(frame)   # GL origin is bottom-left

    def run(self):
        """Blocking render loop. Run in its own thread."""
        import pyvirtualcam
        self._init_gl()
        period = 1.0 / self.r.fps
        with pyvirtualcam.Camera(self.r.width, self.r.height, self.r.fps,
                                 device=self.r.vcam_device,
                                 fmt=pyvirtualcam.PixelFormat.BGR) as cam:
            t0 = time.monotonic()
            last = t0
            while not self._stop.is_set():
                now = time.monotonic()
                dt = now - last
                last = now
                self._update(dt, now - t0)
                frame = self._draw(now - t0)
                cam.send(np.ascontiguousarray(frame[..., ::-1]))   # RGB -> BGR
                cam.sleep_until_next_frame()
