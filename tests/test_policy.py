from dataclasses import replace
import unittest

from scf.agent import Agent
from scf.policy import Policy
from scf.registry import MODELS, load


class PolicyTests(unittest.TestCase):
    def test_action_catalog(self):
        m = load("resnet50")
        self.assertEqual(len(m.options), 18)
        self.assertEqual(m.option("sp2_q4").payload_bytes, 204824)
        self.assertEqual(m.option("sp3_q4").payload_bytes, 108568)
        for i, option in enumerate(m.options):
            self.assertEqual(option.id, i)
            self.assertIs(option, m.option(option.key))

    def test_profile_signature_rejects_reordered_actions(self):
        model = load("resnet50")
        with self.assertRaisesRegex(ValueError, "incompatible"):
            Policy(replace(model, options=model.options[::-1]))

    def test_deployed_actors_respond_to_bandwidth(self):
        models = {name: load(name) for name in MODELS}
        agent = Agent(models)
        window = {"robots": 1, "t": 0, "queued_ms": 0, "decision": 0,
                  "bandwidth_mbps": 5, "bandwidth_source": "probe"}
        for model in models.values():
            slow = agent.decide(model, window)
            fast = agent.decide(model, window, override=1000)
            self.assertNotEqual(slow["option"], fast["option"])
            self.assertEqual(fast["inputs"]["bandwidth_source"], "override")
            self.assertEqual(slow["inputs"]["bandwidth_source"], "probe")
            self.assertLess(model.option(slow["option"]).payload_bytes,
                            model.option(fast["option"]).payload_bytes)

    def test_split_only_maps_actor_indices_to_public_keys(self):
        model = load("resnet50")
        agent = Agent({model.name: model})
        window = {"robots": 2, "t": 1, "queued_ms": 0, "decision": 0}
        picked = set()
        for rate in (5, 100, 1000):
            d = agent.decide(model, window, override=rate, split_only=True)
            option = model.option(d["option"])
            self.assertEqual(option.spec["kind"], "fmq1")
            picked.add(option.key)
            window["decision"] = option.id
        self.assertGreater(len(picked), 1)
