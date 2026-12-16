# FLUX 3 Image Klein support for Forge Neo (and reForge)
# The noise of an edit. A picture grows from random noise, and the seed and the size decide that noise: an edit made
# with the seed and the size that made its picture meets the very noise the picture grew from, and the model
# draws it again: the edit comes out harsher, and a new colour dull and dirty.
# So the noise of an edit is shuffled, in an order that follows from its pictures: any seed works, the same seed and
# pictures still give the same edit, and the edit of an edit is shuffled another way. The same fix as in the Qwen-Image
# 2.1, SenseNova, Ideogram, Ming, MiniMax H3, FIBO 2 and Krea 2 Edit extensions.
# Not only the starting noise: the ancestral samplers add fresh noise at every step, from the same seed, so both are
# shuffled. Text to image never is. Torch only, for both Forges.

import functools
import hashlib

import torch


def pictures_key(pictures) -> int:
    """A number that stands for an edit's pictures (tensors in [0, 1]), 0 without any."""
    if not pictures:
        return 0
    digest = hashlib.sha256()
    for picture in pictures:
        pixels = picture.detach().float().mul(255).round().clamp(0, 255).to(torch.uint8)
        digest.update(str(tuple(pixels.shape)).encode())
        digest.update(pixels.cpu().contiguous().numpy().tobytes())
    return (int.from_bytes(digest.digest()[:8], "little") >> 1) or 1


def mark(latent: torch.Tensor, picture: torch.Tensor) -> torch.Tensor:
    """The reference latent, remembering the key of its picture's pixels: Forge Neo's engine keeps latents only, and its
    autoencoder samples them without a seed, so a key made from them could change from one edit to the next."""
    latent.flux3_picture_key = pictures_key([picture])
    return latent


def marked_key(latents) -> int:
    """The key of an edit, from the reference latents the DiT is to read, in their order; 0 without any."""
    if not latents:
        return 0
    keys = [getattr(x, "flux3_picture_key", 0) or pictures_key([x]) for x in latents]
    return (int.from_bytes(hashlib.sha256(str(keys).encode()).digest()[:8], "little") >> 1) or 1


def shuffle(noise: torch.Tensor, key: int) -> torch.Tensor:
    """The noise with its positions in the order of key, each with its channels, so it stays Gaussian; 0 changes
    nothing."""
    if not key:
        return noise
    height, width = noise.shape[-2:]
    order = torch.randperm(height * width, generator=torch.Generator().manual_seed(key)).to(noise.device)
    return noise.flatten(-2)[..., order].reshape(noise.shape)


# --- Forge Neo --------------------------------------------------------------------------------------------------------


class ShuffledRNG:
    """Forge Neo's ImageRNG of an edit, which the samplers that add noise on the way draw it from."""

    def __init__(self, rng, key: int):
        self._rng, self.shuffled_by = rng, key

    def __getattr__(self, name):
        if name.startswith("_"):  # a copy being made has no _rng yet
            raise AttributeError(name)
        return getattr(self._rng, name)

    def next(self):
        return shuffle(self._rng.next(), self.shuffled_by)


def shuffle_pass(p, noise, key: int) -> None:
    """Before a sampling pass of Forge Neo (process_before_every_sampling), whose noise it drew from p.rng: the pass
    starts from that noise shuffled, or from what another extension put in its place, and goes on drawing shuffled."""
    if not key or noise is None or getattr(p.rng, "shuffled_by", 0) == key:
        return  # the last: a second pass on the same p.rng, so its noise came shuffled already
    changed = getattr(p, "modified_noise", None)
    p.modified_noise = shuffle(noise if changed is None else changed, key)
    p.rng = ShuffledRNG(p.rng, key)


# --- reForge ----------------------------------------------------------------------------------------------------------

HOOKED = "_flux3_edit_noise"  # on comfy's modules, not on the functions: another extension may wrap those afterwards


def hook_comfy(key) -> None:
    """Every noise reForge samples from comes from these two functions of ComfyUI's; they are only changed while key()
    gives a number, during an edit. Once: a UI reload imports the extension's script again."""
    import comfy.k_diffusion.sampling
    import comfy.sample

    def starting(original):
        @functools.wraps(original)
        def prepare_noise(*args, **kwargs):
            number = key()
            return shuffle(original(*args, **kwargs), number) if number else original(*args, **kwargs)
        return prepare_noise

    def on_the_way(original):
        @functools.wraps(original)
        def default_noise_sampler(*args, **kwargs):
            draw, number = original(*args, **kwargs), key()
            return (lambda *sigmas, **named: shuffle(draw(*sigmas, **named), number)) if number else draw
        return default_noise_sampler

    for module, name, wrapper in ((comfy.sample, "prepare_noise", starting),
                                  (comfy.k_diffusion.sampling, "default_noise_sampler", on_the_way)):
        if not getattr(module, HOOKED, False):
            setattr(module, name, wrapper(getattr(module, name)))
            setattr(module, HOOKED, True)
