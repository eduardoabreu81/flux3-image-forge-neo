"""reForge CPU check of FLUX 3's reference recipe and layout repair (no weights, no GPU).
Not part of the unittest suite (it needs a reForge install). From the reForge folder, with its venv:
    venv\\Scripts\\python.exe <extension>\\tests\\reforge_cpu_check.py <extension folder>"""
import os
import sys
import types

REFORGE = os.getcwd()
EXT = sys.argv[1]
sys.argv = sys.argv[:1]  # the WebUI's own argument parser reads the command line when its modules load
sys.path[:0] = [REFORGE, EXT]

import torch  # noqa: E402

import comfy.cli_args  # noqa: E402

comfy.cli_args.args.cpu = True
import comfy.supported_models  # noqa: E402
from modules import initialize  # noqa: E402

initialize.imports()  # the WebUI's import order (its modules import each other)
from modules import shared_init  # noqa: E402

shared_init.initialize()  # the WebUI's options, as at startup (no model loads)
from modules_forge import family_hints, family_ui, families, native_pipeline  # noqa: E402

from forge_flux3 import reforge  # noqa: E402

ok = True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name + (f"  ({detail})" if detail else ""))


check("reforge.available()", reforge.available())
problems = reforge.check()
check("reforge.check() finds nothing missing", not problems, "; ".join(problems))
check("before apply: reForge shows no reference field for FLUX 3", not family_ui.takes_references(families.describe(comfy.supported_models.Flux3({"image_model": "flux3", "hidden_size": 3072}))))
import comfy.k_diffusion.sampling  # noqa: E402
import comfy.sample  # noqa: E402

from forge_flux3.native import edit_noise  # noqa: E402

LATENT = torch.zeros(1, 128, 48, 64)
PLAIN_NOISE = comfy.sample.prepare_noise(LATENT, 42)
PLAIN_DRAW = comfy.k_diffusion.sampling.default_noise_sampler(LATENT, seed=42)(1.0, 0.5)
reforge.apply()
later = comfy.sample.prepare_noise
comfy.sample.prepare_noise = lambda *a, **k: later(*a, **k)  # another extension, before the UI reloads
reforge.apply()


def noise_of(key):
    """Whether reForge's noise is the seed's own, shuffled once by key: the starting one and an ancestral sampler's."""
    draw = comfy.k_diffusion.sampling.default_noise_sampler(LATENT, seed=42)(1.0, 0.5)
    return torch.equal(comfy.sample.prepare_noise(LATENT, 42), edit_noise.shuffle(PLAIN_NOISE, key)) and torch.equal(draw, edit_noise.shuffle(PLAIN_DRAW, key))


check("noise: the seed's own without an edit", noise_of(0))
check("recipe registered once", (family_hints.HINTS[reforge.FAMILY].get("recipes") or ()).count(reforge.RECIPE) == 1)
family = families.describe(comfy.supported_models.Flux3({"image_model": "flux3", "hidden_size": 3072}))
check("family has the recipe, on by default", reforge.RECIPE in family.recipes and reforge.RECIPE in family.defaults.get("recipes", {}))
check("family keeps its own defaults", family.defaults.get("steps") == 16 and family.defaults.get("cfg") == 1.0, str(family.defaults))
check("reForge shows its Reference images field for it", family_ui.takes_references(family))
p = types.SimpleNamespace(variant_recipes=None, variant_recipe=None, recipes=None)
active = native_pipeline.active(p, family, "encode")
check("the native path runs the recipe", active and active[0][1] is reforge.text_encode_flux3_reference, str(active))

big = torch.rand(1, 2048, 3072, 3)
small = torch.rand(1, 512, 512, 3)
out_big, out_small = reforge.to_megapixels(big), reforge.to_megapixels(small)
check("a large picture comes down to about 1 MP on the 16 grid", out_big.shape[1] * out_big.shape[2] <= 1024 * 1024 and out_big.shape[1] % 16 == 0 and out_big.shape[2] % 16 == 0, str(tuple(out_big.shape[1:3])))
check("a small picture is never enlarged", tuple(out_small.shape[1:3]) == (512, 512))


class FakeClip:
    def tokenize(self, text, **kw):
        self.text = text
        return {"text": text}

    def encode_from_tokens_scheduled(self, tokens):
        return [[torch.zeros(1, 4, 8), {}]]


class FakeVae:
    def __init__(self):
        self.shapes = []

    def encode(self, x):
        self.shapes.append(tuple(x.shape))
        return torch.zeros(1, 32, x.shape[1] // 16, x.shape[2] // 16)


clip, vae = FakeClip(), FakeVae()
reforge.text_encode_flux3_reference(clip, "a cat on the sofa", vae=vae)
check("text alone: the seed's own noise", noise_of(0))
other = torch.rand(1, 800, 600, 4)
cond = reforge.text_encode_flux3_reference(clip, "a cat on the sofa", vae=vae, image1=big, image2=other)
key = edit_noise.pictures_key([big, other])
check("edit: its noise shuffled once by its pictures, after a UI reload too", key != 0 and noise_of(key))
reforge.start()
check("the next generation has the seed's own noise again", noise_of(0))
check("recipe: the prompt as reForge encodes it", clip.text == "a cat on the sofa")
check("recipe: RGB pictures at about 1 MP to the VAE", all(s[-1] == 3 for s in vae.shapes) and vae.shapes[1][1:3] == (800, 592), str(vae.shapes))
check("recipe: reference latents on the conditioning", len(cond[0][1].get("reference_latents", [])) == 2)

broken = 'a room ["id": "a", "bbox": [0, 0, 0.5, 0.5], "desc": "lamp", "id": "b", "bbox": [0.5, 0.5, 1, 1], "desc": "chair"]'
fixed = 'a room [{"id": "a", "bbox": [0, 0, 0.5, 0.5], "desc": "lamp"}, {"id": "b", "bbox": [0.5, 0.5, 1, 1], "desc": "chair"}]'
batch = types.SimpleNamespace(prompts=[broken, "plain prompt"], hr_prompts=[broken], negative_prompts=["blurry"])
same = batch.prompts
reforge.repair_prompts(batch)
import json  # noqa: E402

check("layout JSON repaired in place", batch.prompts is same and json.loads(batch.prompts[0][len("a room "):]) == json.loads(fixed[len("a room "):]), batch.prompts[0])
check("other prompts unchanged", batch.prompts[1] == "plain prompt" and batch.negative_prompts == ["blurry"])
check("hires prompts repaired too", batch.hr_prompts[0] == batch.prompts[0])
print("\nRESULT:", "ALL PASS" if ok else "SOME FAILED")
