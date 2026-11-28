from unittest import TestCase

import torch

from infm_sota2.model import GPTModelV2, build_model
from tests.helpers import TINY_CONFIG

CPU = torch.device("cpu")


class BuildModelTest(TestCase):
    def test_build_model_is_seeded(self):
        first = build_model(GPTModelV2, TINY_CONFIG, seed=1, device=CPU)
        second = build_model(GPTModelV2, TINY_CONFIG, seed=1, device=CPU)

        for key, value in first.state_dict().items():
            self.assertTrue(torch.equal(value, second.state_dict()[key]), key)
