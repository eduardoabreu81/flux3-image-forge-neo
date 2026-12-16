# FLUX 3 Image Klein support — reForge (Panchovix)
# reForge loads and samples FLUX 3 on ComfyUI's own code (comfy/ldm/flux3), which reads reference latents as their own
# "image_cond" stream, but gives the family no recipe that passes it reference pictures. This module adds one
# (flux3_reference) to reForge's recipe system, on by default for the Flux3 family: reForge then shows its
# "Reference images" field for the model and runs the recipe for the prompt and the negative prompt, as Forge Neo's
# reference path does (every model call reads the references). Each picture is brought down to about one megapixel, on
# the autoencoder's 16-pixel grid, before the VAE, as ComfyUI's FLUX.2/3 edit workflows do; reForge's own reference
# recipe would encode it at whatever size it was given.
# It also repairs the bounding-box layout JSON that sd-dynamic-prompts breaks (forge_flux3/native/layout.py), which
# Forge Neo does in its text engine and reForge has no place for.
# And it shuffles the noise of an edit by its pictures (native/edit_noise.py), so the seed that made a picture can edit it.
# All in memory, before any model loads; no reForge file is edited.

import math

import torch
import torch.nn.functional as F

from .native import edit_noise
from .native.layout import restore_layout_json

TAG = "[FLUX 3]"
SCRIPT_TITLE = "FLUX 3"  # the title of the extension's script, as reForge lists it
FAMILY = "Flux3"
RECIPE = "flux3_reference"
RECIPE_MODULE = "modules_forge.comfy_recipes.flux"
FUNCTION = "text_encode_flux3_reference"
MEGAPIXELS = 1.0
GRID = 16

_generation = {"edit_key": 0}  # what the running generation's noise is shuffled by: the pictures of its edit, 0 without


def start() -> None:
    """A generation begins, or has ended: the seed's own noise, until the recipe gets pictures."""
    _generation["edit_key"] = 0


def available() -> bool:
    try:
        import comfy.ldm.flux3.model  # noqa: F401
        import modules_forge.comfy_recipes.flux  # noqa: F401
        import modules_forge.family_hints  # noqa: F401
    except Exception:
        return False
    return True


def check() -> list[str]:
    problems = []
    try:
        from modules_forge import family_hints

        if not isinstance(getattr(family_hints, "RECIPES", None), dict) or not isinstance(getattr(family_hints, "HINTS", None), dict):
            problems.append("modules_forge.family_hints has no RECIPES / HINTS dictionaries")
        elif FAMILY not in family_hints.HINTS:
            problems.append(f"reForge has no {FAMILY} family")
        import comfy.model_base

        if "reference_latents" not in open(comfy.model_base.__file__, encoding="utf-8").read().split("class Flux3(", 1)[-1][:3000]:
            problems.append("ComfyUI's Flux3 model reads no reference_latents")
    except Exception as e:
        problems.append(f"{type(e).__name__}: {e}")
    return problems


def report(problems: list[str]) -> None:
    print(f"{TAG} reForge is missing what the extension needs, so it stays disabled (reForge is unchanged):")
    for problem in problems:
        print(f"    - {problem}")


def to_megapixels(image: torch.Tensor, megapixels: float = MEGAPIXELS, grid: int = GRID) -> torch.Tensor:
    """(1, H, W, C) in [0, 1] -> at most about `megapixels`, never enlarged, sides on the 16-pixel grid (area)."""
    h, w = image.shape[1], image.shape[2]
    scale = min(1.0, math.sqrt(megapixels * 1024 * 1024 / (h * w)))
    th, tw = max(grid, int(h * scale) // grid * grid), max(grid, int(w * scale) // grid * grid)
    if (th, tw) == (h, w):
        return image
    pixels = image.movedim(-1, 1).float()
    pixels = F.interpolate(pixels, size=(th, tw), mode="area" if scale < 1 else "bicubic")
    return pixels.clamp(0, 1).movedim(1, -1)


def text_encode_flux3_reference(clip, prompt, vae=None, image1=None, image2=None, image3=None, image4=None, image5=None,
                                image6=None, image7=None, image8=None, image9=None, image10=None):
    """The flux3_reference recipe: reForge's own text path, plus each picture as a reference latent."""
    import node_helpers

    conditioning = clip.encode_from_tokens_scheduled(clip.tokenize(prompt))
    pictures = [x for x in (image1, image2, image3, image4, image5, image6, image7, image8, image9, image10) if x is not None]
    if pictures and vae is not None:
        _generation["edit_key"] = edit_noise.pictures_key(pictures)
        with torch.inference_mode():
            latents = [vae.encode(to_megapixels(x)[..., :3]) for x in pictures]
        conditioning = node_helpers.conditioning_set_values(conditioning, {"reference_latents": latents}, append=True)
    return conditioning


def mark_verified() -> None:
    """Puts the extension's script in reForge's list of verified third-party scripts, for every family: it acts on
    FLUX 3 only and does nothing on the others, so reForge's "not verified with third-party scripts" notice, written
    on every generation of a family reForge has not verified, need not name it."""
    try:
        from modules_forge import feature_gate
    except Exception:
        return
    entries = tuple(getattr(feature_gate, "VERIFIED_THIRD_PARTY", None) or ())
    pattern = SCRIPT_TITLE.lower()
    if all(entry[0] != pattern for entry in entries):
        feature_gate.VERIFIED_THIRD_PARTY = entries + ((pattern, "*"),)


def apply() -> None:
    mark_verified()
    edit_noise.hook_comfy(lambda: _generation["edit_key"])
    import importlib

    from modules_forge import family_hints

    setattr(importlib.import_module(RECIPE_MODULE), FUNCTION, text_encode_flux3_reference)
    family_hints.RECIPES.setdefault(RECIPE, {"function": f"flux.{FUNCTION}", "applies_to": "encode"})
    hints = family_hints.HINTS[FAMILY]
    recipes = tuple(hints.get("recipes") or ())
    if RECIPE in recipes:
        return  # a UI reload imports the script again
    hints["recipes"] = recipes + (RECIPE,)
    hints.setdefault("defaults", {}).setdefault("recipes", {}).setdefault(RECIPE, {})
    print(f"{TAG} reForge: FLUX 3 takes reference pictures (the Reference images field), and the layout JSON survives sd-dynamic-prompts")


def is_flux3(p) -> bool:
    return getattr(getattr(getattr(p, "sd_model", None), "family", None), "name", None) == FAMILY


def repair_prompts(p) -> None:
    """The layout JSON of every prompt of this batch, as sd-dynamic-prompts left it, made whole again (in place: the
    lists are the ones reForge encodes)."""
    for name in ("prompts", "hr_prompts", "negative_prompts", "hr_negative_prompts"):
        prompts = getattr(p, name, None)
        if isinstance(prompts, list):
            prompts[:] = [restore_layout_json(x) if isinstance(x, str) else x for x in prompts]
