# ComfyUI-H3AltAngle/h3_alt_angle_nodes.py
"""Alt angle for MiniMax H3: the same moment of a clip from a second camera.

The method is siraxe's split-screen trick (Banodoco Discord, September 2026): put the clip in one half of a
canvas twice its size, keep that half fixed, and ask for the other half as a second camera on the same scene.
H3 keeps the two views in step because it draws them together.

Three nodes, all stock-ComfyUI underneath:
  Setup        clip frames (+ sound) -> a wide H3 AV latent whose noise mask keeps the clip's half, a thin black
               divider and (optionally) the clip's sound, and leaves the other half to be drawn.
  Prompt       the split-screen instruction + your one-line scene description -> conditioning.
  Split views  the decoded wide video -> the new view alone, and both views side by side.

Sampling is any stock sampler (SamplerCustomAdvanced + BasicGuider, or KSampler at cfg 1) at full denoise:
ComfyUI's own masked sampling for H3 keeps everything the mask marks as kept.
"""
import math

ALT_ANGLE_VERSION = "1.0.0"
LOG = "[H3 Alt Angle]"
FPS = 24
AUDIO_LATENT_FPS = 40
LATENT_SCALE = 16        # H3 video VAE: 16 pixels per latent cell
SNAP = 32                # one DiT patch (2x2 latent cells); view sizes and the divider stay on it

PLACEMENTS = ("auto", "side by side", "stacked")
DIVIDERS = ("32 px", "none", "64 px")
VIEW_SIZES = ("544 short edge", "480 short edge", "640 short edge", "768 short edge", "clip size")
SOUND_MODES = ("keep the clip's sound", "draw new sound")

# The camera text that goes in the second view's instruction.
CAMERA_PRESETS = {
    "reverse": "the reverse angle, the camera placed directly opposite the source camera, framing the subject from the other side of the scene",
    "orbit": "a smooth 360-degree orbit around the subject, steadily rising in altitude until it reaches eye level, keeping the subject centered while the background perspective wraps around",
    "profile": "a clean side profile, the camera at eye level ninety degrees from the source view",
    "low angle": "a low-angle shot looking up at the subject from knee height, slow push in",
    "high angle": "a high-angle shot looking down at the subject from above the head, holding steady",
    "close-up": "a tight close-up on the subject's face and eyes, shallow focus, the same expressions and speech",
    "wide": "a wide establishing view that shows the whole subject and the surrounding space",
    "over the shoulder": "an over-the-shoulder view from behind the subject, looking at what the subject faces",
    "overhead": "a top-down overhead view from directly above the subject, slowly rotating",
    "custom": "",
}
CAMERA_CHOICES = tuple(CAMERA_PRESETS)


# ----------------------------------------------------------------------
# H3 frame grid
# ----------------------------------------------------------------------
def grid_frames(n):
    """Largest H3 clip length (17k + 5 frames) that fits in n frames, or 0."""
    n = int(n)
    if n < 5:
        return 0
    return ((n - 5) // 17) * 17 + 5


def video_latent_t(frame_count):
    return 2 if frame_count <= 5 else ((frame_count - 5) // 17) * 5 + 2


def audio_latent_t(frame_count):
    return round(frame_count / float(FPS) * AUDIO_LATENT_FPS)


def snap32(v):
    return max(64, int(round(float(v) / SNAP)) * SNAP)


def view_size(choice, src_w, src_h, width=0, height=0):
    """(w, h) of each view, both multiples of 32."""
    if int(width or 0) > 0 and int(height or 0) > 0:
        return snap32(width), snap32(height)
    if choice == "clip size":
        return snap32(src_w), snap32(src_h)
    try:
        short = int(str(choice).split()[0])
    except (ValueError, IndexError):
        short = 544
    if src_w >= src_h:
        return snap32(src_w * short / float(src_h)), snap32(short)
    return snap32(short), snap32(src_h * short / float(src_w))


def plan_canvas(view_w, view_h, placement="auto", divider="32 px"):
    """The canvas layout every node shares."""
    if placement not in PLACEMENTS:
        placement = "auto"
    if placement == "auto":
        placement = "stacked" if view_h > view_w else "side by side"
    div = 0 if divider == "none" else (64 if divider == "64 px" else 32)
    if placement == "side by side":
        canvas_w, canvas_h, gen0 = view_w * 2 + div, view_h, view_w + div
    else:
        canvas_w, canvas_h, gen0 = view_w, view_h * 2 + div, view_h + div
    return {"version": ALT_ANGLE_VERSION, "placement": placement, "view_w": int(view_w), "view_h": int(view_h),
            "divider_px": int(div), "gen0": int(gen0), "canvas_w": int(canvas_w), "canvas_h": int(canvas_h)}


# ----------------------------------------------------------------------
# prompt
# ----------------------------------------------------------------------
def camera_text(camera, custom=""):
    custom = " ".join(str(custom or "").split())
    if custom:
        return custom
    preset = CAMERA_PRESETS.get(str(camera or ""), "")
    return preset or CAMERA_PRESETS["reverse"]


def split_screen_text(plan, camera):
    """siraxe's split-screen instruction, worded for this canvas."""
    first, second = ("left", "right") if plan["placement"] == "side by side" else ("top", "bottom")
    if plan.get("divider_px"):
        bar = "a thin black %s divider bar" % ("vertical" if plan["placement"] == "side by side" else "horizontal")
    else:
        bar = "a hard edge"
    return ("Seen in split screen from two different camera angles, two separate camera views side by side, separated by %s. "
            "The %s view is the source camera and stays exactly as it is. "
            "The %s view is a second camera on the same scene, the same subject and the same action at the same instant, seen from %s. "
            "Both camera views remain synchronized in motion and timing. The two views are separate framings and never merge into one wide picture; "
            "the %s view is not a continuation of the %s picture."
            % (bar, first, second, camera, second, first))


def build_prompt(plan, scene, camera, custom=""):
    scene = " ".join(str(scene or "").split())
    head = split_screen_text(plan, camera_text(camera, custom))
    return head + (" " + scene if scene else "")


# ----------------------------------------------------------------------
# pixels
# ----------------------------------------------------------------------
def pick_frames_24(n_src, src_fps, start_s, seconds):
    """Indices of source frames at 24 fps timing from start_s, as many as fit H3's grid."""
    src_fps = float(src_fps) if src_fps and float(src_fps) > 0 else float(FPS)
    first = max(0, int(round(float(start_s) * src_fps)))
    avail_s = max(0.0, (n_src - first) / src_fps)
    want_s = avail_s if not seconds or float(seconds) <= 0 else min(avail_s, float(seconds))
    count = grid_frames(int(math.floor(want_s * FPS + 1e-6)))
    idx = [min(n_src - 1, first + int(math.floor(i * src_fps / FPS + 1e-6))) for i in range(count)]
    return idx


def resize_frames(frames, w, h):
    """[N,H,W,C] -> [N,h,w,3], cover-crop to the view's shape (centered)."""
    import torch
    import torch.nn.functional as F
    frames = frames[..., :3]
    n, sh, sw, _ = frames.shape
    if sw == w and sh == h:
        return frames
    scale = max(w / float(sw), h / float(sh))
    rw, rh = max(w, int(math.ceil(sw * scale))), max(h, int(math.ceil(sh * scale)))
    out = torch.empty((n, h, w, 3), dtype=frames.dtype, device=frames.device)
    mode = "area" if scale < 1.0 else "bicubic"
    for i in range(0, n, 16):  # in small batches: a long clip stays light on memory
        x = frames[i:i + 16].movedim(-1, 1)
        x = F.interpolate(x, size=(rh, rw), mode=mode, **({} if mode == "area" else {"align_corners": False}))
        y0, x0 = (rh - h) // 2, (rw - w) // 2
        out[i:i + 16] = x[:, :, y0:y0 + h, x0:x0 + w].movedim(1, -1).clamp(0.0, 1.0)
    return out


def canvas_frames(view, plan):
    """[N,h,w,3] -> [N,canvas_h,canvas_w,3]: the clip in the first half, black elsewhere."""
    import torch
    n = view.shape[0]
    out = torch.zeros((n, plan["canvas_h"], plan["canvas_w"], 3), dtype=view.dtype, device=view.device)
    out[:, :plan["view_h"], :plan["view_w"], :] = view
    return out


def preview_frame(canvas, plan):
    """First frame with the half H3 draws tinted blue."""
    img = canvas[:1].clone()
    g = plan["gen0"]
    region = img[:, :, g:, :] if plan["placement"] == "side by side" else img[:, g:, :, :]
    region[..., 0] = region[..., 0] * 0.5 + 0.10
    region[..., 1] = region[..., 1] * 0.5 + 0.22
    region[..., 2] = region[..., 2] * 0.5 + 0.42
    return img


def split_views(frames, plan, source=None):
    """Decoded canvas frames -> (new view, both views). With source, the clip's half and the divider in
    'both views' are the clip's own pixels instead of their VAE round trip."""
    import torch
    n, h, w, _ = frames.shape
    sy, sx = h / float(plan["canvas_h"]), w / float(plan["canvas_w"])
    if plan["placement"] == "side by side":
        g = int(round(plan["gen0"] * sx))
        new = frames[:, :, g:, :]
    else:
        g = int(round(plan["gen0"] * sy))
        new = frames[:, g:, :, :]
    both = frames
    if source is not None and (h, w) == (plan["canvas_h"], plan["canvas_w"]):
        k = min(n, int(source.shape[0]))
        both = frames.clone()
        src = source[:k].to(both.device)
        src = src.to(both.dtype) / 255.0 if src.dtype == torch.uint8 else src.to(both.dtype)
        both[:k, :plan["view_h"], :plan["view_w"], :] = src
        if plan["placement"] == "side by side":
            both[:k, :, plan["view_w"]:plan["gen0"], :] = 0.0
        else:
            both[:k, plan["view_h"]:plan["gen0"], :, :] = 0.0
    return new.contiguous(), both.contiguous()


# ----------------------------------------------------------------------
# latents
# ----------------------------------------------------------------------
def video_mask(plan, latent_t):
    """[1,1,T,H/16,W/16]: 0 keeps (the clip's half + divider), 1 is drawn (the new half)."""
    import torch
    hl, wl = plan["canvas_h"] // LATENT_SCALE, plan["canvas_w"] // LATENT_SCALE
    m = torch.ones((1, 1, int(latent_t), hl, wl), dtype=torch.float32)
    g = plan["gen0"] // LATENT_SCALE
    if plan["placement"] == "side by side":
        m[..., :g] = 0.0
    else:
        m[..., :g, :] = 0.0
    return m


def encode_sound(audio_vae, audio, start_s, frame_count):
    """The clip's sound from start_s for frame_count frames -> (latent [1,32,2,T], frames of real sound)."""
    import torch
    waveform = audio["waveform"]
    sr = int(audio["sample_rate"])
    a0 = int(round(float(start_s) * sr))
    a1 = a0 + int(math.ceil(frame_count / float(FPS) * sr))
    clip = waveform[:1, :, a0:a1]
    vae_sr = int(getattr(audio_vae, "audio_sample_rate", 32000) or 32000)
    if sr != vae_sr and clip.shape[-1] > 0:
        try:
            import comfy.audio
            clip = comfy.audio.resample(clip, sr, vae_sr)
        except Exception:
            import torchaudio
            clip = torchaudio.functional.resample(clip, sr, vae_sr)
    want = audio_latent_t(frame_count)
    if clip.shape[-1] == 0:
        return None, 0
    z = audio_vae.encode(clip.movedim(1, -1))
    real = min(int(z.shape[-1]), want)
    if z.shape[-1] < want:
        z = torch.cat([z, torch.zeros(z.shape[:-1] + (want - z.shape[-1],), dtype=z.dtype, device=z.device)], dim=-1)
    return z[..., :want].contiguous(), real


def trimmed_sound(audio, start_s, frame_count):
    """The clip's sound for the frames used, untouched (for the final video)."""
    import torch
    seconds = frame_count / float(FPS)
    if not isinstance(audio, dict) or "waveform" not in audio:
        return {"waveform": torch.zeros((1, 2, int(seconds * 44100))), "sample_rate": 44100}
    sr = int(audio["sample_rate"])
    a0 = int(round(float(start_s) * sr))
    w = audio["waveform"][:1, :, a0:a0 + int(round(seconds * sr))]
    need = int(round(seconds * sr)) - w.shape[-1]
    if need > 0:
        w = torch.cat([w, torch.zeros(w.shape[:-1] + (need,), dtype=w.dtype, device=w.device)], dim=-1)
    return {"waveform": w.contiguous(), "sample_rate": sr}


# ----------------------------------------------------------------------
# nodes
# ----------------------------------------------------------------------
class H3AltAngleSetup:
    CATEGORY = "MiniMax H3/Alt angle"
    FUNCTION = "setup"
    RETURN_TYPES = ("LATENT", "ALT_ANGLE", "AUDIO", "IMAGE")
    RETURN_NAMES = ("latent", "alt_angle", "clip_sound", "canvas_preview")
    OUTPUT_TOOLTIPS = (
        "The wide H3 latent for the sampler (full denoise). Its mask keeps the clip's half and the divider.",
        "The canvas layout, for the Prompt and Split views nodes.",
        "The clip's own sound for the frames used, untouched, for the final video.",
        "The first frame of the canvas; the tinted half is the one H3 draws.",
    )
    DESCRIPTION = ("Puts a clip in one half of a canvas twice its size and leaves the other half for H3 to draw as a "
                   "second camera on the same moment (siraxe's split-screen trick). Use one continuous shot.")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE", {"tooltip": "The clip's frames (for example from Load Video > Get Video Components)."}),
                "vae": ("VAE", {"tooltip": "The MiniMax H3 video VAE."}),
                "start_seconds": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 36000.0, "step": 0.1,
                                            "tooltip": "Where in the clip to start."}),
                "seconds": ("FLOAT", {"default": 5.0, "min": 0.0, "max": 60.0, "step": 0.1,
                                      "tooltip": "How much of the clip to use (0 = to the end). Rounded down to H3's frame grid. "
                                                 "Up to about 15 s is what H3 was trained on; the doubled canvas also makes each second slower."}),
                "view_size": (list(VIEW_SIZES), {"default": VIEW_SIZES[0],
                                                 "tooltip": "Size of each view. The canvas is two views plus the divider."}),
                "placement": (list(PLACEMENTS), {"default": "auto",
                                                 "tooltip": "Where the new view goes. Auto: beside a landscape or square clip, below a portrait one."}),
                "divider": (list(DIVIDERS), {"default": DIVIDERS[0],
                                             "tooltip": "A black bar between the views. It helps H3 keep them as two separate pictures."}),
                "sound": (list(SOUND_MODES), {"default": SOUND_MODES[0],
                                              "tooltip": "Keep the clip's sound fixed (the new view follows it), or let H3 draw new sound."}),
            },
            "optional": {
                "audio": ("AUDIO", {"tooltip": "The clip's sound."}),
                "audio_vae": ("VAE", {"tooltip": "The MiniMax H3 audio VAE, needed to keep the clip's sound."}),
                "fps": ("FLOAT", {"forceInput": True, "tooltip": "The clip's frame rate (Get Video Components gives it). "
                                                                  "Frames are taken at H3's 24 fps timing so the sound stays in sync. Unwired = 24."}),
                "width": ("INT", {"default": 0, "min": 0, "max": 4096, "step": 32,
                                  "tooltip": "Set both width and height to choose each view's size yourself (0 = use view size)."}),
                "height": ("INT", {"default": 0, "min": 0, "max": 4096, "step": 32}),
            },
        }

    def setup(self, images, vae, start_seconds, seconds, view_size, placement, divider, sound,
              audio=None, audio_vae=None, fps=None, width=0, height=0):
        import torch
        import comfy.nested_tensor
        if images is None or images.ndim != 4 or images.shape[0] < 5:
            raise ValueError("%s needs at least 5 frames of the clip" % LOG)
        src_fps = float(fps) if fps else float(FPS)
        idx = pick_frames_24(int(images.shape[0]), src_fps, start_seconds, seconds)
        if len(idx) < 5:
            raise ValueError("%s the clip has fewer than 5 frames after start_seconds %.2f" % (LOG, float(start_seconds)))
        fc = len(idx)
        consecutive = idx == list(range(idx[0], idx[0] + fc))
        frames = images[idx[0]:idx[0] + fc] if consecutive else images[torch.tensor(idx, dtype=torch.long)]
        # (the view_size input shadows the module function of the same name)
        vw, vh = view_size_of(view_size, int(images.shape[2]), int(images.shape[1]), width, height)
        plan = plan_canvas(vw, vh, placement, divider)
        view = resize_frames(frames.float(), vw, vh)
        canvas = canvas_frames(view, plan)
        video = vae.encode(canvas).float()  # float32 like the stock empty H3 latent
        t = video_latent_t(fc)
        if video.ndim != 5 or int(video.shape[2]) != t:
            raise ValueError("%s the VAE returned latent %s; a MiniMax H3 video VAE gives [1, 24, %d, %d, %d]. "
                             "Is the H3 video VAE wired?" % (LOG, tuple(video.shape), t, plan["canvas_h"] // 16, plan["canvas_w"] // 16))
        at = audio_latent_t(fc)
        keep_sound = sound == SOUND_MODES[0]
        a_lat, a_real, note = None, 0, ""
        if keep_sound and audio is not None and audio_vae is not None:
            a_lat, a_real = encode_sound(audio_vae, audio, start_seconds, fc)
        if a_lat is None:
            if keep_sound:
                note = " (no sound wired, or no audio VAE: H3 draws the sound)"
            a_lat = torch.zeros((1, 32, 2, at), dtype=video.dtype, device=video.device)
        a_lat = a_lat.to(device=video.device, dtype=video.dtype)
        vmask = video_mask(plan, t).to(video.device)
        amask = torch.ones((1, 1, 2, at), dtype=torch.float32, device=video.device)
        if a_real > 0:
            amask[..., :a_real] = 0.0
        latent = {"samples": comfy.nested_tensor.NestedTensor((video, a_lat)),
                  "noise_mask": comfy.nested_tensor.NestedTensor((vmask, amask))}
        # the clip's own pixels for "both views", kept as 8-bit (a quarter of the memory of float frames)
        source = view.mul(255.0).round().clamp(0, 255).to(torch.uint8).cpu()
        info = dict(plan, frames=fc, fps=FPS, seconds=round(fc / float(FPS), 3), start_seconds=float(start_seconds),
                    source=source, sound_kept=bool(a_real > 0))
        side = "right" if plan["placement"] == "side by side" else "below"
        print("%s canvas %dx%d: the clip at %dx%d, the new view %s, %s divider | %d frames (%.2f s from %.2f s, 24 fps timing%s)"
              " | sound: %s%s" % (LOG, plan["canvas_w"], plan["canvas_h"], vw, vh, side,
                                  ("%d px" % plan["divider_px"]) if plan["divider_px"] else "no",
                                  fc, fc / float(FPS), float(start_seconds),
                                  "" if abs(src_fps - FPS) < 0.01 else ", from %.3g fps" % src_fps,
                                  "kept from the clip" if a_real > 0 else "drawn by H3", note), flush=True)
        if fc > 362:
            print("%s %d frames is past the ~15 s H3 was trained on; shorter clips hold together better." % (LOG, fc), flush=True)
        return (latent, info, trimmed_sound(audio, start_seconds, fc), preview_frame(canvas, plan))


def view_size_of(choice, src_w, src_h, width=0, height=0):
    return view_size(choice, src_w, src_h, width, height)


class H3AltAnglePrompt:
    CATEGORY = "MiniMax H3/Alt angle"
    FUNCTION = "encode"
    RETURN_TYPES = ("CONDITIONING", "STRING")
    RETURN_NAMES = ("positive", "prompt")
    OUTPUT_TOOLTIPS = ("For the guider or sampler (H3 needs no negative).", "The full text sent to H3.")
    DESCRIPTION = "The split-screen instruction for the canvas plus your description of the scene, encoded for H3."

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "clip": ("CLIP", {"tooltip": "The MiniMax H3 text encoder (Qwen3-VL)."}),
                "alt_angle": ("ALT_ANGLE", {"tooltip": "From H3 Alt Angle Setup."}),
                "scene": ("STRING", {"multiline": True, "default": "",
                                     "tooltip": "One or two plain lines: who is in the shot, where, and what happens. "
                                                "The new view has nothing else to go on."}),
                "camera": (list(CAMERA_CHOICES), {"default": "reverse", "tooltip": "Where the second camera stands."}),
            },
            "optional": {
                "custom_camera": ("STRING", {"multiline": False, "default": "",
                                             "tooltip": "Your own camera description; used instead of the preset when filled."}),
            },
        }

    def encode(self, clip, alt_angle, scene, camera, custom_camera=""):
        text = build_prompt(alt_angle, scene, camera, custom_camera)
        if not str(scene or "").strip():
            print("%s no scene description: one plain line about who and where gives the new view much more to go on." % LOG,
                  flush=True)
        try:
            tokens = clip.tokenize(text, images=[])
        except TypeError:
            tokens = clip.tokenize(text)
        cond = clip.encode_from_tokens_scheduled(tokens)
        print("%s camera: %s" % (LOG, camera_text(camera, custom_camera)), flush=True)
        return (cond, text)


class H3AltAngleSplitViews:
    CATEGORY = "MiniMax H3/Alt angle"
    FUNCTION = "split"
    RETURN_TYPES = ("IMAGE", "IMAGE")
    RETURN_NAMES = ("new_view", "both_views")
    OUTPUT_TOOLTIPS = ("The second camera on its own, at the view size.",
                       "The whole canvas: the clip and the new view side by side (or stacked).")
    DESCRIPTION = "Cuts the decoded wide video back into the new view, and the two views together."

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE", {"tooltip": "The decoded wide video (VAE Decode)."}),
                "alt_angle": ("ALT_ANGLE", {"tooltip": "From H3 Alt Angle Setup."}),
                "exact_clip_in_both": ("BOOLEAN", {"default": True,
                                                   "tooltip": "In both_views, show the clip's own pixels in its half instead of their pass through the VAE."}),
            },
        }

    def split(self, images, alt_angle, exact_clip_in_both=True):
        new, both = split_views(images, alt_angle, alt_angle.get("source") if exact_clip_in_both else None)
        return (new, both)


NODE_CLASS_MAPPINGS = {
    "H3AltAngleSetup": H3AltAngleSetup,
    "H3AltAnglePrompt": H3AltAnglePrompt,
    "H3AltAngleSplitViews": H3AltAngleSplitViews,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "H3AltAngleSetup": "H3 Alt Angle Setup",
    "H3AltAnglePrompt": "H3 Alt Angle Prompt",
    "H3AltAngleSplitViews": "H3 Alt Angle Split Views",
}
