import unittest

import torch
from torchvision.models import resnet50

from scf.quantization import packet_size
from scf.resnet50 import FEATURE_SHAPES, run_head, run_tail, split_resnet50


class ResNet50Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(123)
        cls.model = resnet50(weights=None).eval()
        cls.image = torch.randn(1, 3, 224, 224)

    @torch.inference_mode()
    def test_fp32_matches_unsplit_and_quantized_logits_are_finite(self):
        expected = self.model(self.image)
        for split, shape in FEATURE_SHAPES.items():
            with self.subTest(split=split):
                head, tail = split_resnet50(self.model, split)
                packet = run_head(head, self.image, 32)
                torch.testing.assert_close(run_tail(tail, packet, split), expected)
                packet = run_head(head, self.image, 4)
                self.assertEqual(len(packet), packet_size(shape, 4))
                logits = run_tail(tail, packet, split)
                self.assertEqual(logits.shape, expected.shape)
                self.assertTrue(torch.isfinite(logits).all())

    def test_mismatched_split(self):
        head, _ = split_resnet50(self.model, 2)
        _, tail = split_resnet50(self.model, 3)
        with self.assertRaisesRegex(ValueError, "expected shape"):
            run_tail(tail, run_head(head, self.image), 3)
