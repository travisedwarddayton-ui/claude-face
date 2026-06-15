"""Build an 'Interview' scene in OBS via obs-websocket: orb (left) + camera (right)."""
import sys
import obsws_python as obs

ORB_DEVICE = sys.argv[1] if len(sys.argv) > 1 else "/dev/video10"
CAM_DEVICE = sys.argv[2] if len(sys.argv) > 2 else "/dev/video0"
PASSWORD = "REDACTED_OBS_PASSWORD"
SCENE = "Interview"

cl = obs.ReqClient(host="localhost", port=4455, password=PASSWORD, timeout=5)
print("connected to OBS", cl.get_version().obs_version)

vs = cl.get_video_settings()
W, H = vs.base_width, vs.base_height
print(f"canvas {W}x{H}")

kinds = cl.get_input_kind_list(False).input_kinds
v4l2 = "v4l2_input" if "v4l2_input" in kinds else next(k for k in kinds if "v4l2" in k)
print("v4l2 kind:", v4l2)

# fresh scene (remove old if present)
try:
    cl.remove_scene(SCENE)
    print("removed old scene")
except Exception:
    pass
cl.create_scene(SCENE)

# Explicit format settings — V4L2 sources otherwise land on 0x0 because OBS
# leaves the resolution unset and picks a mode the device/USB won't deliver.
#   Orb (v4l2loopback): pyvirtualcam writes BGR @ 1280x960 -> BGR3 / 1280x960
#   Cam Link 4K: real HDMI capture -> MJPG @ 1920x1080 (custom res_type)
ORB_SETTINGS = {"device_id": ORB_DEVICE, "input": 0,
                "pixelformat": 861030210,        # BGR3 (Emulated)
                "resolution": 5497558139840,     # 1280x960
                "framerate": 4294967326}         # 30.00
CAM_SETTINGS = {"device_id": CAM_DEVICE, "input": 0,
                "pixelformat": 1196444237,       # Motion-JPEG
                "resolution": 8246337209400,     # 1920x1080
                "res_type": 1}                   # custom (not device-default)


def add(name, settings, x):
    item = cl.create_input(SCENE, name, v4l2, settings, True)
    sid = item.scene_item_id
    cl.set_scene_item_transform(SCENE, sid, {
        "boundsType": "OBS_BOUNDS_SCALE_INNER",
        "boundsAlignment": 0,
        "boundsWidth": W / 2,
        "boundsHeight": H,
        "alignment": 5,           # top-left
        "positionX": x,
        "positionY": 0,
    })
    print(f"  + {name} ({settings['device_id']}) at x={x}")
    return sid

add("Claude Orb", ORB_SETTINGS, 0)
add("Camera", CAM_SETTINGS, W / 2)

cl.set_current_program_scene(SCENE)
print(f"scene '{SCENE}' is now active. Hit Record in OBS when ready.")
