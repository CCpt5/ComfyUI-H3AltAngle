"""ComfyUI-H3AltAngle 1.0.0 tests (CPU, no GPU or model files).

Stand-in VAEs follow the H3 latent shapes; the noise mask is checked with ComfyUI's own mask code
(comfy.utils.reshape_mask / pack_latents / unpack_latents and MiniMaxH3._pool_masks_to_token_grid, read from
a ComfyUI checkout: set COMFYUI_PATH, default ../../.. when this pack sits in custom_nodes). Without a
checkout those cases are skipped.
"""
import ast
import importlib.util
import json
import math
import os
import sys
import types
import unittest
from pathlib import Path

import torch

PACK = Path(__file__).resolve().parents[1]
COMFY = Path(os.environ.get("COMFYUI_PATH", PACK.parents[1]))


def _load_pack():
    spec = importlib.util.spec_from_file_location("h3_alt_angle_nodes_t", PACK / "h3_alt_angle_nodes.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _comfy_functions():
    """ComfyUI's own mask helpers, extracted from its source (they only need torch and math)."""
    utils_src = (COMFY / "comfy" / "utils.py").read_text()
    base_src = (COMFY / "comfy" / "model_base.py").read_text()
    out = {}
    tree = ast.parse(utils_src)
    ns = {"torch": torch, "math": math}
    for name in ("repeat_to_batch_size", "reshape_mask", "pack_latents", "unpack_latents"):
        fn = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name][0]
        exec(compile(ast.Module([fn], []), "comfy_utils_" + name, "exec"), ns)
        out[name] = ns[name]
    tree = ast.parse(base_src)
    for cls in [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "MiniMaxH3"]:
        for fn in cls.body:
            if isinstance(fn, ast.FunctionDef) and fn.name == "_pool_masks_to_token_grid":
                fn.decorator_list = []
                exec(compile(ast.Module([fn], []), "comfy_model_base_pool", "exec"), ns)
                out["pool"] = ns["_pool_masks_to_token_grid"]
    return out


def _install_nested_tensor():
    path = COMFY / "comfy" / "nested_tensor.py"
    comfy = sys.modules.get("comfy") or types.ModuleType("comfy")
    sys.modules["comfy"] = comfy
    if path.exists():
        spec = importlib.util.spec_from_file_location("comfy.nested_tensor", path)
        nt = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(nt)
    else:
        nt = types.ModuleType("comfy.nested_tensor")

        class NestedTensor:
            def __init__(self, tensors):
                self.tensors = list(tensors)
                self.is_nested = True

            def unbind(self):
                return self.tensors
        nt.NestedTensor = NestedTensor
    comfy.nested_tensor = nt
    sys.modules["comfy.nested_tensor"] = nt
    audio = types.ModuleType("comfy.audio")
    audio.resample = lambda w, sr, to: torch.nn.functional.interpolate(w, size=int(round(w.shape[-1] * to / sr)), mode="linear")
    comfy.audio = audio
    sys.modules["comfy.audio"] = audio


HAVE_COMFY = (COMFY / "comfy" / "utils.py").exists() and (COMFY / "comfy" / "model_base.py").exists()


class FakeVideoVAE:
    """[N,H,W,3] -> [1,24,T,H/16,W/16]; channel 0 holds each 16x16 block's mean brightness of frame 0."""
    def encode(self, frames):
        n, h, w, _ = frames.shape
        t = 2 if n <= 5 else ((n - 5) // 17) * 5 + 2
        mean = frames[0].mean(-1).reshape(h // 16, 16, w // 16, 16).mean(dim=(1, 3))
        z = torch.zeros((1, 24, t, h // 16, w // 16), dtype=torch.bfloat16)
        z[0, 0] = mean.to(torch.bfloat16)
        return z


class FakeAudioVAE:
    audio_sample_rate = 32000

    def encode(self, wav):  # [1, L, C]
        t = int(round(wav.shape[1] / 32000.0 * 40))
        return torch.ones((1, 32, 2, t))


class FakeClip:
    def __init__(self, takes_images=True):
        self.takes_images = takes_images
        self.text = None

    def tokenize(self, text, **kw):
        if kw and not self.takes_images:
            raise TypeError("no images")
        self.text = text
        return {"t": text}

    def encode_from_tokens_scheduled(self, tokens):
        return [[torch.zeros(1, 4, 8), {"pooled_output": None}]]


def _clip(n=40, w=960, h=544, value=1.0):
    return torch.full((n, h, w, 3), value)


class GridAndPlan(unittest.TestCase):
    def setUp(self):
        self.m = _load_pack()

    def test_grid(self):
        self.assertEqual([self.m.grid_frames(n) for n in (4, 5, 21, 22, 130, 362, 400)], [0, 5, 5, 22, 124, 362, 396])
        self.assertEqual(self.m.video_latent_t(124), 37)

    def test_frames_at_24fps(self):
        idx = self.m.pick_frames_24(300, 30.0, 1.0, 5.0)  # 10 s of 30 fps, 5 s from 1 s
        self.assertEqual(len(idx), 107)
        self.assertEqual(idx[0], 30)
        self.assertEqual(idx[24], 60, "one second later at 24 fps timing is 30 source frames later")
        self.assertEqual(len(self.m.pick_frames_24(130, None, 0, 0)), 124, "0 seconds = to the end")

    def test_view_size(self):
        vs = self.m.view_size
        self.assertEqual(vs("544 short edge", 1920, 1080), (960, 544))
        self.assertEqual(vs("544 short edge", 1080, 1920), (544, 960))
        self.assertEqual(vs("clip size", 864, 480), (864, 480))
        self.assertEqual(vs("544 short edge", 1920, 1080, 640, 352), (640, 352))

    def test_plan(self):
        p = self.m.plan_canvas(960, 544, "auto", "32 px")
        self.assertEqual((p["placement"], p["canvas_w"], p["canvas_h"], p["gen0"]), ("side by side", 1952, 544, 992))
        p = self.m.plan_canvas(544, 960, "auto", "none")
        self.assertEqual((p["placement"], p["canvas_w"], p["canvas_h"], p["gen0"]), ("stacked", 544, 1920, 960))
        p = self.m.plan_canvas(960, 544, "stacked", "64 px")
        self.assertEqual((p["canvas_h"], p["gen0"]), (1152, 608))


class SetupNode(unittest.TestCase):
    def setUp(self):
        _install_nested_tensor()
        self.m = _load_pack()

    def run_setup(self, **kw):
        args = dict(images=_clip(), vae=FakeVideoVAE(), start_seconds=0.0, seconds=5.0, view_size="544 short edge",
                    placement="auto", divider="32 px", sound="keep the clip's sound",
                    audio={"waveform": torch.zeros(1, 2, 32000 * 6), "sample_rate": 32000}, audio_vae=FakeAudioVAE(), fps=24.0)
        args.update(kw)
        return self.m.H3AltAngleSetup().setup(**args)

    def test_latent_and_mask(self):
        latent, info, sound, preview = self.run_setup()
        video, audio = latent["samples"].unbind()
        vm, am = latent["noise_mask"].unbind()
        self.assertEqual(tuple(video.shape), (1, 24, 12, 34, 122))
        self.assertEqual(video.dtype, torch.float32)
        self.assertEqual(tuple(audio.shape), (1, 32, 2, round(39 / 24 * 40)))
        self.assertEqual(tuple(vm.shape), (1, 1, 12, 34, 122))
        self.assertTrue(torch.all(vm[..., :62] == 0) and torch.all(vm[..., 62:] == 1), "clip + divider kept, new half drawn")
        self.assertTrue(torch.all(am == 0), "the clip's sound is kept")
        self.assertAlmostEqual(float(video[0, 0, 0, :, :60].mean()), 1.0, places=2)
        self.assertEqual(float(video[0, 0, 0, :, 60:].abs().max()), 0.0, "divider and new half start black")
        self.assertEqual(info["frames"], 39)
        self.assertEqual(tuple(info["source"].shape), (39, 544, 960, 3))
        self.assertEqual(info["source"].dtype, torch.uint8)
        self.assertEqual(sound["waveform"].shape[-1], round(39 / 24 * 32000))
        self.assertEqual(tuple(preview.shape), (1, 544, 1952, 3))

    def test_draw_new_sound_and_no_sound(self):
        latent, info, _s, _p = self.run_setup(sound="draw new sound")
        self.assertTrue(torch.all(latent["noise_mask"].unbind()[1] == 1))
        latent, info, sound, _p = self.run_setup(audio=None, audio_vae=None)
        self.assertTrue(torch.all(latent["noise_mask"].unbind()[1] == 1))
        self.assertFalse(info["sound_kept"])
        self.assertEqual(sound["sample_rate"], 44100)

    def test_short_sound_rest_drawn(self):
        latent, info, _s, _p = self.run_setup(audio={"waveform": torch.zeros(1, 2, 32000), "sample_rate": 32000})
        am = latent["noise_mask"].unbind()[1]
        self.assertTrue(torch.all(am[..., :40] == 0) and torch.all(am[..., 40:] == 1), "1 s of sound kept, the rest drawn")

    def test_30fps_and_resize(self):
        latent, info, _s, _p = self.run_setup(images=_clip(n=30, w=1280, h=720), fps=30.0, seconds=0.0)
        self.assertEqual(info["frames"], self.m.grid_frames(int(30 / 30 * 24)))
        self.assertEqual((info["view_w"], info["view_h"]), (960, 544))

    def test_portrait_stacks(self):
        latent, info, _s, _p = self.run_setup(images=_clip(n=22, w=544, h=960))
        vm = latent["noise_mask"].unbind()[0]
        self.assertEqual(info["placement"], "stacked")
        self.assertTrue(torch.all(vm[..., :62, :] == 0) and torch.all(vm[..., 62:, :] == 1))

    def test_too_short(self):
        with self.assertRaises(ValueError):
            self.run_setup(images=_clip(n=4))

    @unittest.skipUnless(HAVE_COMFY, "needs a ComfyUI checkout (COMFYUI_PATH)")
    def test_comfyui_mask_path_keeps_the_edge(self):
        """The sampler's own reshape + pack + the model's 2x2 token pooling leave the mask unchanged:
        no DiT patch straddles the edge between the kept and drawn halves."""
        fx = _comfy_functions()
        for divider in ("32 px", "none", "64 px"):
            latent, info, _s, _p = self.run_setup(divider=divider)
            shapes = [t.shape for t in latent["samples"].unbind()]
            masks = [fx["reshape_mask"](m, s) for m, s in zip(latent["noise_mask"].unbind(), shapes)]
            packed, _ = fx["pack_latents"](masks)
            unpacked = fx["unpack_latents"](packed, shapes)
            fake_self = types.SimpleNamespace(diffusion_model=types.SimpleNamespace(patch_size=(1, 2, 2)))
            pooled = fx["pool"](fake_self, unpacked)
            self.assertTrue(torch.equal(pooled[0], masks[0]), divider)
            self.assertTrue(torch.equal(pooled[1], masks[1]), divider)


class PromptAndSplit(unittest.TestCase):
    def setUp(self):
        _install_nested_tensor()
        self.m = _load_pack()
        self.plan = self.m.plan_canvas(960, 544, "auto", "32 px")

    def test_prompt(self):
        clip = FakeClip()
        cond, text = self.m.H3AltAnglePrompt().encode(clip, self.plan, "Two men at a diner booth.", "reverse")
        self.assertEqual(clip.text, text)
        self.assertTrue(text.startswith("Seen in split screen from two different camera angles"))
        self.assertIn("The left view is the source camera", text)
        self.assertIn("the reverse angle", text)
        self.assertTrue(text.endswith("Two men at a diner booth."))
        _c, text = self.m.H3AltAnglePrompt().encode(FakeClip(takes_images=False), self.m.plan_canvas(544, 960),
                                                     "", "orbit", "a slow crane up")
        self.assertIn("The top view is the source camera", text)
        self.assertIn("seen from a slow crane up", text)
        self.assertIn("a thin black horizontal divider bar", text)

    def test_split(self):
        info = dict(self.plan, source=torch.full((10, 544, 960, 3), 128, dtype=torch.uint8))
        decoded = torch.rand((10, 544, 1952, 3))
        new, both = self.m.H3AltAngleSplitViews().split(decoded, info, True)
        self.assertEqual(tuple(new.shape), (10, 544, 960, 3))
        self.assertTrue(torch.equal(new, decoded[:, :, 992:, :]))
        self.assertTrue(torch.allclose(both[:, :, :960], torch.full((10, 544, 960, 3), 128 / 255.0)))
        self.assertTrue(torch.all(both[:, :, 960:992] == 0))
        self.assertTrue(torch.equal(both[:, :, 992:], decoded[:, :, 992:]))
        new, both = self.m.H3AltAngleSplitViews().split(decoded, info, False)
        self.assertTrue(torch.equal(both, decoded))


class ExampleWorkflow(unittest.TestCase):
    def test_links_and_widgets(self):
        m = _load_pack()
        wf = json.loads((PACK / "example_workflows" / "H3_Alt_Angle.json").read_text())
        nodes = {n["id"]: n for n in wf["nodes"]}
        for lid, a, aslot, b, bslot, typ in wf["links"]:
            self.assertIn(lid, nodes[a]["outputs"][aslot]["links"])
            self.assertEqual(nodes[b]["inputs"][bslot]["link"], lid)
            self.assertEqual(nodes[a]["outputs"][aslot]["type"], typ)
        for n in wf["nodes"]:
            cls = m.NODE_CLASS_MAPPINGS.get(n["type"])
            if not cls:
                continue
            spec = cls.INPUT_TYPES()
            widgets = [k for sec in ("required", "optional") for k, v in spec.get(sec, {}).items()
                       if (isinstance(v[0], list) or v[0] in ("INT", "FLOAT", "STRING", "BOOLEAN")) and not v[1].get("forceInput")]
            self.assertEqual(len(n["widgets_values"]), len(widgets), n["type"])
            sockets = [k for sec in ("required", "optional") for k, v in spec.get(sec, {}).items() if k not in widgets]
            self.assertEqual([i["name"] for i in n["inputs"]], sockets, n["type"])
            self.assertEqual([o["name"] for o in n["outputs"]], list(cls.RETURN_NAMES), n["type"])


if __name__ == "__main__":
    unittest.main()
