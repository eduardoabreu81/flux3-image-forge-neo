# FLUX 3 Image Klein support for Forge Neo (and reForge)
# Entry point: Forge Neo imports every scripts/*.py at startup, before the UI and before any model loads, which is
# when the model gets registered in the checkpoint list. Everything runs in the module scope; any failure leaves
# Forge Neo unchanged and says so in the console.
# On reForge (Panchovix), which loads FLUX 3 itself on ComfyUI's code, the extension adds reference pictures and the
# layout JSON repair only (forge_flux3/reforge.py). On both, the noise of an edit is shuffled (native/edit_noise.py).

import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ENABLED = False
REFORGE = False
HOST = "Forge Neo"

try:
    from forge_flux3 import reforge

    if reforge.available():
        HOST = "reForge"
        _problems = reforge.check()
        if _problems:
            reforge.report(_problems)
        else:
            reforge.apply()
            ENABLED = REFORGE = True
    else:
        from forge_flux3.native import compat

        _problems = compat.check()
        if _problems:
            compat.report(_problems)
        else:
            from forge_flux3.native import patches

            patches.apply()
            ENABLED = True
except Exception:
    print(f"[FLUX 3] failed to enable, {HOST} is unchanged:")
    traceback.print_exc()

if ENABLED and not REFORGE:
    try:
        from forge_flux3.native import presets

        presets.hook()  # Forge Neo's preset registry: on every load, since a UI reload clears the callbacks
    except Exception as e:
        print(f"[FLUX 3] could not add its UI preset: {e}")

if ENABLED and not REFORGE:
    from modules import scripts

    from forge_flux3.native import edit_noise

    class Flux3Edit(scripts.Script):
        """Forge Neo, no UI: an edit can use the seed that made its picture (native/edit_noise.py)."""

        def title(self):
            return "FLUX 3 edit"

        def show(self, is_img2img):
            return scripts.AlwaysVisible

        def process_before_every_sampling(self, p, *args, **kwargs):
            if getattr(p.sd_model, "is_flux3", False):
                edit_noise.shuffle_pass(p, kwargs.get("noise"), p.sd_model.edit_key())

if REFORGE:
    from modules import scripts

    class Flux3Layout(scripts.Script):
        """reForge: repairs the layout JSON after sd-dynamic-prompts has run and before the prompts are encoded; every
        generation starts with the seed's own noise, until the recipe gets pictures."""

        def title(self):
            return "FLUX 3"

        def show(self, is_img2img):
            return scripts.AlwaysVisible

        def ui(self, is_img2img):
            return []

        def process(self, p, *args):
            reforge.start()

        def process_batch(self, p, *args, **kwargs):
            if reforge.is_flux3(p):
                reforge.repair_prompts(p)

        def postprocess(self, p, processed, *args):
            reforge.start()
