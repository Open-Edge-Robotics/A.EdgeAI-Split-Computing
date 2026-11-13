import unittest

from scf.metrics import Bandwidth, Metrics


class MetricsTests(unittest.TestCase):
    def test_concurrent_traffic_uses_busy_time_union(self):
        bw = Bandwidth()
        bw.from_window([(0, 0.32, 1_000_000), (0, 0.32, 1_000_000)], [], 1)
        self.assertAlmostEqual(bw.mbps, 50)
        bw.from_window([], [(0, 0.001, 2000)], 1)
        self.assertEqual(len(bw.samples), 1)
        bw.add(100, "probe")
        self.assertEqual(bw.snapshot()["mbps"], 75)

    def test_latency_window_reset(self):
        metrics = Metrics()
        metrics.on_report([5, 10, 15])
        metrics.on_request(1000)
        w = metrics.roll(0.25, Bandwidth())
        self.assertEqual(w["latency_ms"], 10)
        self.assertEqual(w["uplink_mbps"], 0.032)
        self.assertEqual(metrics.roll(0.25, Bandwidth())["frames"], 0)
