import unittest

import torch
from torchvision.models import resnet50

from scf.resnet50 import FEATURE_SHAPES, split_resnet50


class ResNet50Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(123)
        cls.model = resnet50(weights=None).eval()
        cls.image = torch.randn(1, 3, 224, 224)

    @torch.inference_mode()
    def test_fp32_matches_unsplit(self):
        expected = self.model(self.image)
        for split, shape in FEATURE_SHAPES.items():
            with self.subTest(split=split):
                head, tail = split_resnet50(self.model, split)
                features = head(self.image)
                self.assertEqual(tuple(features.shape), shape)
                torch.testing.assert_close(tail(features), expected)
