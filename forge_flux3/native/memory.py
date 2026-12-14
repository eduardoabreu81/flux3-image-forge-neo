# FLUX 3 Image Klein support for Forge Neo
# The memory a sampling needs, with the reference images counted. Forge Neo sizes it from the picture being made
# alone (KModel.memory_required: the latent's area times memory_usage_factor) and keeps on the GPU as much of the
# model as leaves that much free. The DiT also runs every reference through its blocks in the same sequence: a
# 1024x1024 reference doubles the tokens. Left out of the estimate, the whole model stayed on an 8 GB card, the
# activations no longer fit beside it, and the driver spilled into system memory: an edit took about 5 minutes against
# 25 seconds for a picture with no reference (RTX 2070). Counted, as ComfyUI does for FLUX.2's references
# (extra_conds_shapes), Forge keeps part of the weights off the GPU instead. No Forge import: the CPU tests run it as it is.

import math


def reference_tokens(references) -> int:
    """Tokens the references add to each sample's sequence: one per latent position (B, C, H, W -> H * W)."""
    return sum(math.prod(r.shape[2:]) for r in references or () if r is not None and getattr(r, "dim", lambda: 0)() >= 3)


def with_references(memory_required, references):
    """memory_required(input_shape) scaled by the share of the sequence the references add; references() gives the
    current reference latents (Forge's dynamic_args.ref_latents)."""

    def required(input_shape, *args, **kwargs):
        base = memory_required(input_shape, *args, **kwargs)
        extra = reference_tokens(references())
        area = math.prod(input_shape[2:]) if len(input_shape) > 2 else 0
        if not extra or not area:
            return base
        return base * (area + extra) / area

    required._flux3_references = True
    return required
