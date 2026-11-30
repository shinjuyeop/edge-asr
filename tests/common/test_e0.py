"""E0 통제 음량과 독립 추출에서 쓰는 결정론 비교의 단위 검사."""

import unittest

from edge_asr.dataset import pcm_bytes
from edge_asr.tools.data.e0 import priority, samples, stats


class E0DataTests(unittest.TestCase):
    def test_attenuation_preserves_frames_and_requantizes_without_clipping(self):
        original = pcm_bytes([-32768, 16384, 0, 1, -1])
        self.assertEqual(pcm_bytes(samples(0, original)), original)
        attenuated = samples(-24, original)
        self.assertEqual(list(attenuated), [-2068, 1034, 0, 0, 0])
        self.assertEqual(stats(attenuated)["full_scale_samples"], 0)
        self.assertAlmostEqual(stats(attenuated)["peak_dbfs"], -24, places=2)
        self.assertIsNone(stats(samples(-36, pcm_bytes([0])))["rms_dbfs"])

    def test_priority_is_stable_and_domain_specific(self):
        self.assertEqual(priority("cv", "1"), priority("cv", "1"))
        self.assertNotEqual(priority("cv", "1"), priority("seoul", "1"))
