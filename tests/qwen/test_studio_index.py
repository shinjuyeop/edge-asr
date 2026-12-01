import unittest

from edge_asr.qwen.viewer.indexer import compare, metric


class StudioComparisonTests(unittest.TestCase):
    def test_unmatched_pcm_and_missing_fields_block_deltas(self):
        keys = ("pcm", "sources", "pacing", "gap_s", "cpu_max_khz", "normalization")
        base = dict(
            id="a", conditions=dict.fromkeys(keys, 1), metrics={"cer": metric("cer", 0.1, 100)}
        )
        alternative = {**base, "id": "b", "conditions": {**base["conditions"], "pcm": 2}}
        row = compare(base, [alternative])[0]
        self.assertEqual(row["warnings"], ["pcm"])
        self.assertEqual(row["deltas"], {})
        changed = {**base, "id": "c", "metrics": {"cer": metric("cer", 0.05, 100)}}
        row = compare(base, [changed])[0]
        self.assertAlmostEqual(row["deltas"]["cer"]["relative_change"], -0.5)

    def test_word_sample_identity_and_resource_scope_are_checked(self):
        keys = ("pcm", "sources", "pacing", "gap_s", "cpu_max_khz", "normalization")
        metrics = {
            "clock": metric("clock", 1500),
            "word_delay": metric("word_delay", 1.0, 10) | {"sample_key": "one"},
            "rss": metric("rss", 700, scope="process"),
        }
        base = {"id": "a", "conditions": dict.fromkeys(keys, 1), "metrics": metrics}
        other = {
            **base,
            "id": "b",
            "metrics": {
                **metrics,
                "word_delay": metric("word_delay", 1.1, 10) | {"sample_key": "two"},
                "rss": metric("rss", 800, scope="process tree"),
            },
        }
        limits = compare(base, [other])[0]["metric_limits"]
        self.assertEqual(limits, {"word_delay": "samples", "rss": "scope"})
