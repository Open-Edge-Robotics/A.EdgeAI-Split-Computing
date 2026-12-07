import struct
import unittest

import numpy as np

from scf.quantization import BIT_WIDTHS, decode_features, encode_features, packet_size


class QuantizationTests(unittest.TestCase):
    def test_channel_error_bound_and_batch_independence(self):
        rng = np.random.default_rng(123)
        x = rng.normal(size=(2, 3, 7, 5)).astype(np.float32)
        x[0, 0] = -2.5
        x[1, 0] = 0
        x[1, 1] *= 100
        x = x.transpose(0, 1, 3, 2)
        for bits in (2, 4, 8):
            with self.subTest(bits=bits):
                packet = encode_features(x, bits)
                y = decode_features(packet, expected_shape=x.shape)
                self.assertEqual(y.dtype, np.float32)
                self.assertEqual(len(packet), packet_size(x.shape, bits))
                step = np.ptp(x, axis=(2, 3), keepdims=True) / (2**bits - 1)
                self.assertTrue(np.all(np.abs(x - y) <= step / 2 + 1e-5))
                np.testing.assert_array_equal(y[:, 0], x[:, 0])

    def test_bit_order_and_last_partial_byte(self):
        for bits, values, packed in (
            (2, [0, 1, 2, 3, 1], b"\xe4\x01"),
            (4, [0, 15, 3], b"\xf0\x03"),
            (8, [1, 2, 256], b"\x00\x01\xff"),
        ):
            with self.subTest(bits=bits):
                x = np.array(values, dtype=np.float32).reshape(1, 1, 1, -1)
                packet = encode_features(x, bits)
                self.assertEqual(packet[24 + 8:], packed)
                np.testing.assert_array_equal(decode_features(packet), x)

    def test_fp32_is_lossless(self):
        x = np.array([[[[-1.25, -0.0, 0.125, 1e9]]]], dtype=np.float32)
        packet = encode_features(x, 32)
        self.assertEqual(len(packet), 24 + x.nbytes)
        self.assertEqual(decode_features(packet).tobytes(), x.tobytes())

    def test_default_packet_size(self):
        x = np.zeros((1, 512, 28, 28), dtype=np.float32)
        self.assertEqual(len(encode_features(x)), 204824)
        self.assertEqual(packet_size((1, 1024, 14, 14), 4), 108568)

    def test_invalid_input(self):
        for x in (np.zeros((1, 2, 3)), np.zeros((1, 1, 1, 0)),
                  np.full((1, 2, 1, 1), np.inf), np.full((1, 2, 1, 1), np.nan)):
            with self.assertRaises(ValueError):
                encode_features(x)
        with self.assertRaises(ValueError):
            encode_features(np.ones((1, 1, 1, 1)), bits=3)
        with self.assertRaises(TypeError):
            encode_features(np.zeros((1, 1, 1, 1), dtype=np.uint8))

    def test_invalid_packets(self):
        x = np.ones((1, 1, 2, 2), dtype=np.float32)
        p = encode_features(x)
        for bad in (p[:12], p[:-1], p + b"x", b"oops" + p[4:], p[:4] + b"\x03" + p[5:],
                    p[:24] + struct.pack("<ff", 2, 1) + p[32:],
                    p[:24] + struct.pack("<f", np.nan) + p[28:],
                    encode_features(x, 32)[:-4] + struct.pack("<f", np.inf)):
            with self.assertRaises(ValueError):
                decode_features(bad)
        with self.assertRaises(ValueError):
            decode_features(p, expected_shape=(1, 1, 1, 4))
