"""The noise of an edit (native/edit_noise.py): shuffled by its pictures, once, whatever Forge runs it."""

import copy
import sys
import types

import pytest
import torch

from forge_flux3.native import edit_noise


class RNG:
    """Forge Neo's ImageRNG: every next() is fresh noise of the seed's."""

    def __init__(self, seed):
        self.generator, self.shape = torch.Generator().manual_seed(seed), (128, 24, 32)

    def next(self):
        return torch.randn(2, *self.shape, generator=self.generator)


def picture(seed=0):
    return torch.rand(1, 64, 96, 3, generator=torch.Generator().manual_seed(seed))


def test_the_noise_is_the_same_numbers_in_another_order():
    noise, key = RNG(42).next(), edit_noise.pictures_key([picture()])
    shuffled = edit_noise.shuffle(noise, key)
    assert shuffled.shape == noise.shape and abs(float((shuffled * noise).mean())) < 0.05
    # every position keeps its channels
    assert torch.allclose(shuffled.sum(1).flatten(1).sort().values, noise.sum(1).flatten(1).sort().values)


def test_the_pictures_decide_the_order():
    noise, first, second = RNG(42).next(), picture(0), picture(1)
    key = edit_noise.pictures_key([first])
    assert torch.equal(edit_noise.shuffle(noise, key), edit_noise.shuffle(noise, edit_noise.pictures_key([first.clone()])))
    assert len({key, edit_noise.pictures_key([second]), edit_noise.pictures_key([first, second]),
                edit_noise.pictures_key([second, first])}) == 4


def test_without_pictures_nothing_changes():
    noise, p = RNG(42).next(), types.SimpleNamespace(rng=RNG(42), modified_noise=None)
    rng = p.rng
    edit_noise.shuffle_pass(p, noise, edit_noise.pictures_key([]))
    assert edit_noise.pictures_key([]) == 0 and edit_noise.shuffle(noise, 0) is noise
    assert p.rng is rng and p.modified_noise is None


def test_forge_neo_starts_and_goes_on_with_shuffled_noise():
    plain, key = RNG(42), edit_noise.pictures_key([picture()])
    p = types.SimpleNamespace(rng=RNG(42), modified_noise=None)
    edit_noise.shuffle_pass(p, p.rng.next(), key)
    assert torch.equal(p.modified_noise, edit_noise.shuffle(plain.next(), key))
    # what an ancestral sampler draws at each step
    assert torch.equal(p.rng.next(), edit_noise.shuffle(plain.next(), key))
    assert p.rng.shape == plain.shape and copy.copy(p.rng).shuffled_by == key


def test_a_second_pass_on_the_same_rng_is_not_shuffled_twice():
    key = edit_noise.pictures_key([picture()])
    p = types.SimpleNamespace(rng=RNG(42), modified_noise=None)
    edit_noise.shuffle_pass(p, p.rng.next(), key)
    rng, p.modified_noise = p.rng, None  # Forge takes it
    edit_noise.shuffle_pass(p, p.rng.next(), key)
    assert p.rng is rng and p.modified_noise is None


def test_another_extensions_noise_is_the_one_shuffled():
    key, other = edit_noise.pictures_key([picture()]), RNG(7).next()
    p = types.SimpleNamespace(rng=RNG(42), modified_noise=other)
    edit_noise.shuffle_pass(p, p.rng.next(), key)
    assert torch.equal(p.modified_noise, edit_noise.shuffle(other, key))


@pytest.fixture
def comfy(monkeypatch):
    """ComfyUI's two functions reForge's noise comes from."""
    def prepare_noise(latent_image, seed, noise_inds=None):
        return torch.randn(latent_image.shape, generator=torch.Generator().manual_seed(seed))

    def default_noise_sampler(x, seed=None):
        generator = torch.Generator().manual_seed(seed)
        return lambda sigma, sigma_next: torch.randn(x.shape, generator=generator)

    root, sample, k_diffusion, sampling = (types.ModuleType(n) for n in (
        "comfy", "comfy.sample", "comfy.k_diffusion", "comfy.k_diffusion.sampling"))
    sample.prepare_noise, sampling.default_noise_sampler = prepare_noise, default_noise_sampler
    root.sample, root.k_diffusion, k_diffusion.sampling = sample, k_diffusion, sampling
    for module in (root, sample, k_diffusion, sampling):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    return types.SimpleNamespace(sample=sample, sampling=sampling, plain=(prepare_noise, default_noise_sampler))


def test_reforge_shuffles_once_after_a_ui_reload(comfy):
    latent, state = torch.zeros(1, *RNG(0).shape), {"key": 0}
    edit_noise.hook_comfy(lambda: state["key"])
    # another extension wraps the function afterwards, and then the UI reloads
    inner = comfy.sample.prepare_noise
    comfy.sample.prepare_noise = lambda *args, **kwargs: inner(*args, **kwargs)
    edit_noise.hook_comfy(lambda: state["key"])
    start, on_the_way = comfy.plain[0](latent, 42), comfy.plain[1](latent, seed=42)(1.0, 0.5)
    assert torch.equal(comfy.sample.prepare_noise(latent, 42), start)
    assert torch.equal(comfy.sampling.default_noise_sampler(latent, seed=42)(1.0, 0.5), on_the_way)
    state["key"] = key = edit_noise.pictures_key([picture()])
    assert torch.equal(comfy.sample.prepare_noise(latent, 42), edit_noise.shuffle(start, key))
    assert torch.equal(comfy.sampling.default_noise_sampler(latent, seed=42)(1.0, 0.5),
                       edit_noise.shuffle(on_the_way, key))


def test_forge_neo_references_go_by_their_pixels_not_by_their_latents():
    # Forge Neo's autoencoder samples a latent without a seed: the same picture gives another latent every time
    first, second = picture(0), picture(1)
    latent = lambda p: edit_noise.mark(torch.randn(1, 128, 4, 6), p)  # noqa: E731
    key = edit_noise.marked_key([latent(first)])
    assert key and key == edit_noise.marked_key([latent(first)])
    assert len({key, edit_noise.marked_key([latent(second)]), edit_noise.marked_key([latent(first), latent(second)]),
                edit_noise.marked_key([latent(second), latent(first)])}) == 4
    assert edit_noise.marked_key([]) == 0
    # a reference another extension added itself still counts
    assert edit_noise.marked_key([torch.randn(1, 128, 4, 6)]) not in (0, key)
