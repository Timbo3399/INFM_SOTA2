from unittest import TestCase

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from infm_sota2.model import GPTModelV2
from tests.helpers import TINY_CONFIG


class GPTModelV2Test(TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.tokens = torch.randint(0, 20, (2, 6))

    def test_ignores_future_tokens(self):
        model = GPTModelV2(TINY_CONFIG).eval()
        changed = self.tokens.clone()
        changed[:, 4:] = (changed[:, 4:] + 1) % 20

        self.assertTrue(
            torch.allclose(model(self.tokens)[:, :4], model(changed)[:, :4])
        )

    def test_math_kernel_gives_same_logits(self):
        model = GPTModelV2(TINY_CONFIG).eval()

        with sdpa_kernel(SDPBackend.MATH):
            math_logits = model(self.tokens)

        self.assertTrue(torch.allclose(model(self.tokens), math_logits, atol=1e-6))

    def test_has_no_mask_buffer(self):
        keys = GPTModelV2(TINY_CONFIG).state_dict()

        self.assertEqual([key for key in keys if "mask" in key], [])

    def test_rejects_emb_dim_not_divisible_by_heads(self):
        with self.assertRaisesRegex(ValueError, "n_heads"):
            GPTModelV2({**TINY_CONFIG, "n_heads": 3})
