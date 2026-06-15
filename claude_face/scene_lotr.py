"""Palantír scene: a FLUX-rendered hooded wizard in a misty chamber (background,
cross-faded by emotion) with the live talking face swirling inside a crystal ball
in the foreground.

Subclasses OrbFace to reuse all the living-ness (blink/gaze/breath/smoothing and
the affect->parameter mapping). Only the GL program, textures and draw differ.
"""
from __future__ import annotations

import os
import threading

import numpy as np

from .config import Config
from .face import OrbFace, _approach

ASSETS = os.path.join(os.path.dirname(__file__), "assets")

# classifier / engine label -> scene file stem (fallback to neutral if missing)
SCENE_FOR = {
    "neutral": "neutral", "joy": "joy", "surprise": "surprise", "anger": "anger",
    "sadness": "sadness", "fear": "fear", "disgust": "anger", "thinking": "thinking",
    "curious": "surprise",
}

VERT = """
#version 330
in vec2 in_pos; out vec2 uv;
void main(){ uv = in_pos*0.5+0.5; gl_Position = vec4(in_pos,0.0,1.0); }
"""

FRAG = """
#version 330
in vec2 uv; out vec4 frag;
uniform vec2 u_res; uniform float u_time;
uniform sampler2D u_bgA; uniform sampler2D u_bgB; uniform float u_bgBlend;
uniform vec2 u_ball; uniform float u_R;
uniform float u_hue,u_pulse,u_eye_open,u_eye_curve,u_brow,u_mouth_open,u_mouth_curve,u_blink;
uniform vec2 u_gaze;

float hash(vec2 p){ return fract(sin(dot(p,vec2(127.1,311.7)))*43758.5453); }
float noise(vec2 p){ vec2 i=floor(p),f=fract(p); f=f*f*(3.-2.*f);
  float a=hash(i),b=hash(i+vec2(1,0)),c=hash(i+vec2(0,1)),d=hash(i+vec2(1,1));
  return mix(mix(a,b,f.x),mix(c,d,f.x),f.y); }
float fbm(vec2 p){ float v=0.,a=.5; for(int i=0;i<5;i++){v+=a*noise(p);p*=2.02;a*=.5;} return v; }
vec3 hsv2rgb(vec3 c){ vec4 K=vec4(1.,2./3.,1./3.,3.); vec3 p=abs(fract(c.xxx+K.xyz)*6.-K.www);
  return c.z*mix(K.xxx,clamp(p-K.xxx,0.,1.),c.y); }

void main(){
  vec2 p = (uv*u_res - .5*u_res)/u_res.y;          // +y up
  vec2 buv = vec2(uv.x, 1.0-uv.y);                  // bg texture is top-row-first
  vec3 bg = mix(texture(u_bgA,buv).rgb, texture(u_bgB,buv).rgb, u_bgBlend);
  vec3 col = bg;

  vec2 q = p - u_ball;
  float r = length(q);
  float d = r - u_R;

  if(d < 0.12){
    float inside = smoothstep(0.008,-0.008,d);
    // refraction lens through the glass
    vec2 nrm = q/u_R;
    vec2 ruv = buv - nrm*0.05*inside;
    vec3 refr = mix(texture(u_bgA,ruv).rgb, texture(u_bgB,ruv).rgb, u_bgBlend);

    // swirling mist
    float ang = atan(q.y,q.x) + u_time*0.25 + r*3.0;
    vec2 sw = vec2(cos(ang),sin(ang))*r;
    float mist = pow(fbm(sw*7.0 + u_time*0.15), 1.5);
    vec3 mistcol = hsv2rgb(vec3(u_hue,0.75,0.45+0.6*mist))*(0.5+0.7*u_pulse);
    vec3 ball = mix(refr*0.45, mistcol, 0.72);

    // face features in ball-local coords (-1..1)
    vec2 e = q/u_R;
    float feat=0.0;
    float eyeY=0.16, eyeX=0.32;
    for(int s=-1;s<=1;s+=2){
      vec2 ee=e-vec2(float(s)*eyeX,eyeY); ee-=u_gaze*0.04;
      float oh=mix(0.02,0.15,u_eye_open*u_blink);
      float cu=u_eye_curve*0.08*(1.-smoothstep(0.,0.18,abs(ee.x)));
      vec2 g=vec2(ee.x/0.12,(ee.y+cu)/oh);
      feat=max(feat,1.0-smoothstep(0.0,0.32,length(g)-1.0));
    }
    for(int s=-1;s<=1;s+=2){
      vec2 bb=e-vec2(float(s)*eyeX,eyeY+0.25+u_brow*0.07);
      vec2 g=vec2(bb.x/0.15,bb.y/0.028);
      feat=max(feat,(1.0-smoothstep(0.,0.4,length(g)-1.0))*smoothstep(0.1,0.7,u_brow));
    }
    {
      vec2 m=e-vec2(0.0,-0.32);
      float base=-u_mouth_curve*0.9*(m.x*m.x);
      float mh=mix(0.02,0.19,u_mouth_open);
      vec2 g=vec2(m.x/0.30,(m.y+base)/mh);
      feat=max(feat,1.0-smoothstep(0.0,0.32,length(g)-1.0));
    }
    vec3 facecol = hsv2rgb(vec3(u_hue+0.02,0.45,1.0));
    ball = mix(ball, facecol, feat*0.92);
    ball += feat*0.35*facecol;

    // fresnel-ish bright rim + specular glint
    float fres = pow(1.0-clamp((u_R-r)/u_R,0.,1.),3.0);
    ball += fres*0.7*hsv2rgb(vec3(u_hue,0.3,1.0));
    vec2 gl = q - vec2(-u_R*0.35,u_R*0.40);
    ball += smoothstep(0.09,0.0,length(gl))*0.55;

    col = mix(col, ball, inside);
    // outer halo glow
    float halo = exp(-max(d,0.0)*7.0)*(0.35+0.5*u_pulse);
    col += halo*hsv2rgb(vec3(u_hue,0.8,1.0));
  }

  col *= 1.0 - 0.30*pow(length(uv-0.5)*1.2,2.0);
  frag = vec4(clamp(col,0.,1.),1.0);
}
"""


class PalantirFace(OrbFace):
    def __init__(self, cfg: Config):
        super().__init__(cfg)
        self._scene_cur = "neutral"
        self._scene_tgt = "neutral"
        self._bg_blend = 1.0
        self._tex: dict[str, object] = {}
        # crystal ball placement (right foreground), in p-space (+y up)
        self.ball_center = (0.34, -0.10)
        self.ball_R = 0.30

    # --- emotion also drives which wizard scene we cross-fade to ---
    def set_emotion(self, name: str, intensity: float = 1.0):
        super().set_emotion(name, intensity)
        scene = SCENE_FOR.get(name, "neutral")
        with self._lock:
            if scene != self._scene_tgt and scene in self._tex:
                self._scene_cur = self._scene_tgt
                self._scene_tgt = scene
                self._bg_blend = 0.0

    def _load_textures(self):
        from PIL import Image
        ctx = self._ctx
        fallback = None
        for stem in set(SCENE_FOR.values()):
            path = os.path.join(ASSETS, f"scene_{stem}.png")
            if os.path.exists(path):
                img = Image.open(path).convert("RGB").resize((self.r.width, self.r.height))
                tex = ctx.texture((self.r.width, self.r.height), 3, img.tobytes())
                tex.repeat_x = tex.repeat_y = False
                self._tex[stem] = tex
                fallback = fallback or tex
        if not self._tex:                       # no assets yet -> dark fallback
            data = (np.zeros((self.r.height, self.r.width, 3), np.uint8) + 12).tobytes()
            tex = ctx.texture((self.r.width, self.r.height), 3, data)
            self._tex["neutral"] = tex
        # ensure every scene key resolves
        fb = self._tex.get("neutral") or next(iter(self._tex.values()))
        for stem in set(SCENE_FOR.values()):
            self._tex.setdefault(stem, fb)

    def _init_gl(self):
        import moderngl
        self._ctx = moderngl.create_standalone_context()
        ctx = self._ctx
        self.prog = ctx.program(vertex_shader=VERT, fragment_shader=FRAG)
        quad = np.array([-1, -1, 3, -1, -1, 3], dtype="f4")
        self.vbo = ctx.buffer(quad.tobytes())
        self.vao = ctx.simple_vertex_array(self.prog, self.vbo, "in_pos")
        self.tex = ctx.texture((self.r.width, self.r.height), 3)
        self.fbo = ctx.framebuffer(color_attachments=[self.tex])
        self._load_textures()
        self.prog["u_res"].value = (float(self.r.width), float(self.r.height))
        self.prog["u_ball"].value = self.ball_center
        self.prog["u_R"].value = self.ball_R
        self.prog["u_bgA"].value = 0
        self.prog["u_bgB"].value = 1

    def _update(self, dt: float, now: float):
        super()._update(dt, now)
        self._bg_blend = _approach(self._bg_blend, 1.0, dt, 0.35)
        if self._bg_blend > 0.995 and self._scene_cur != self._scene_tgt:
            self._scene_cur = self._scene_tgt

    def _draw(self, now: float):
        self.fbo.use()
        self._ctx.clear(0.0, 0.0, 0.0)
        self._tex[self._scene_cur].use(0)
        self._tex[self._scene_tgt].use(1)
        u = self.prog
        u["u_time"].value = now
        u["u_bgBlend"].value = float(self._bg_blend)
        u["u_hue"].value = self.p["hue"]
        u["u_pulse"].value = self.p["pulse"]
        u["u_eye_open"].value = self.p["eye_open"]
        u["u_blink"].value = self._blink
        u["u_eye_curve"].value = self.p["eye_curve"]
        u["u_brow"].value = self.p["brow"]
        u["u_mouth_open"].value = self.p["mouth_open"]
        u["u_mouth_curve"].value = self.p["mouth_curve"]
        u["u_gaze"].value = (float(self._gaze[0]), float(self._gaze[1]))
        self.vao.render()
        data = self.fbo.read(components=3)
        frame = np.frombuffer(data, dtype=np.uint8).reshape(self.r.height, self.r.width, 3)
        return np.flipud(frame)
