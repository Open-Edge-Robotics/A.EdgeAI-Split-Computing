import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torchvision.models import resnet50

from scf import registry
from scf.cache import read_cache, write_cache
from scf.options.resnet50 import RobotResNet50, EdgeResNet50
from scf.options.smolvla import pack, pack4, unpack, unpack4


class RuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(17)
        net = resnet50(weights=None).eval()
        cls.model = registry.load("resnet50")
        cls.robot, cls.edge = RobotResNet50("cpu", net), EdgeResNet50("cpu", net)
        cls.image = np.random.default_rng(17).integers(0, 256, registry.FRAME_SHAPE, dtype=np.uint8)

    def test_real_and_virtual_options_match_registered_sizes(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cache.zip"
            write_cache(path, self.model, self.robot, [(27, None, self.image)])
            with self.assertRaises(ValueError):
                read_cache(path, registry.load("smolvla"))
            cache = read_cache(path, self.model)
        baseline = cache[0][0][3]
        self.assertEqual(len(baseline), 5)
        for o in self.model.options[1:]:
            with self.subTest(key=o.key):
                uid, label, body, top5 = cache[o.id][0]
                self.assertEqual(uid, 27)
                self.assertEqual(len(body), o.payload_bytes)
                self.assertIsNone(top5)
                result, _ = self.edge.serve(o, self.edge.decode(o, body, uid), {})
                self.assertEqual(len(result["top5"]), 5)
                if o.key == "raw" or o.spec["bits"] == 32:
                    self.assertEqual(result["top5"], baseline)

    def test_split_mismatch(self):
        o = self.model.option("sp2_q4")
        body, _, _ = self.robot.run(o, self.image, 0)
        for key in ("sp2_q8", "sp3_q4", "raw", "local"):
            with self.assertRaises(ValueError):
                self.edge.decode(self.model.option(key), body, 0)

    def test_smolvla_tensor_layout(self):
        values = torch.tensor([0, 2, 7, 10, 15])
        packet = {"q0": pack4(values), "state": torch.arange(8, dtype=torch.float32),
                  "tokens": torch.tensor([1, 8, 9], dtype=torch.int16),
                  "emb": torch.randn(1, 2, 3).bfloat16()}
        decoded = unpack(pack(packet))
        for name, x in packet.items():
            torch.testing.assert_close(decoded[name], x)
        self.assertTrue(torch.equal(unpack4(decoded["q0"], values.shape), values))
