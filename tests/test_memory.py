# FLUX 3 Image Klein support for Forge Neo
# The sampling memory estimate counts the reference images' tokens (forge_flux3/native/memory.py).

import unittest

import torch

from forge_flux3.native import memory


def estimate(input_shape):
    # Forge's KModel.memory_required: linear in the latent's area (batch included)
    return float(input_shape[0] * input_shape[2] * input_shape[3])


class TestMemory(unittest.TestCase):
    def test_no_reference_left_as_it_is(self):
        for refs in ([], None, [None]):
            required = memory.with_references(estimate, lambda refs=refs: refs)
            self.assertEqual(required([2, 128, 64, 64]), estimate([2, 128, 64, 64]))

    def test_a_reference_the_picture_size_doubles_it(self):
        refs = [torch.zeros(1, 128, 64, 64)]
        required = memory.with_references(estimate, lambda: refs)
        self.assertEqual(required([2, 128, 64, 64]), 2 * estimate([2, 128, 64, 64]))

    def test_several_references_add_up(self):
        refs = [torch.zeros(1, 128, 64, 64), torch.zeros(1, 128, 32, 32)]
        required = memory.with_references(estimate, lambda: refs)
        self.assertAlmostEqual(required(input_shape=[2, 128, 64, 64]) / estimate([2, 128, 64, 64]), 1 + 1 + 0.25)

    def test_references_read_at_each_call(self):
        refs = []
        required = memory.with_references(estimate, lambda: refs)
        self.assertEqual(required([2, 128, 64, 64]), estimate([2, 128, 64, 64]))
        refs.append(torch.zeros(1, 128, 64, 64))
        self.assertEqual(required([2, 128, 64, 64]), 2 * estimate([2, 128, 64, 64]))


if __name__ == "__main__":
    unittest.main()
