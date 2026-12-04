import hashlib
import math
import unittest
from array import array

from edge_asr.adapters.input_gain import InputGain


class InputGainTests(unittest.TestCase):
    def test_quiet_onset_is_boosted_without_changing_pcm_or_frame_count(self):
        trace = []
        processor = InputGain("rms24", trace.append)
        raw = array("f", [0] * 320 + [2 / 32768, -2 / 32768] * 160)
        before = raw.tobytes()
        output = processor.process(raw)
        self.assertEqual(raw.tobytes(), before)
        self.assertEqual(len(output), len(raw))
        self.assertEqual(output[:320], raw[:320])
        self.assertGreater(abs(output[-1]), abs(raw[-1]) * 15)
        self.assertEqual(trace[-1]["start_frame"], 320)
        self.assertEqual(processor.metadata()["float32_sha256"], hashlib.sha256(output).hexdigest())

    def test_gain_carry_is_peak_limited_and_silence_resets_to_unity(self):
        processor = InputGain("fixed12")
        processor.process(array("f", [8 / 32768] * 1600))
        loud = processor.process(array("f", [0.94] * 320))
        self.assertLessEqual(max(loud), 0.98 + 1e-7)
        quiet = processor.process(array("f", [8 / 32768] * 320 + [0] * 320))
        self.assertEqual(max(quiet[320:]), 0)
        self.assertEqual(processor.previous_gain, 1)
        self.assertEqual(processor.metadata()["clipped_samples"], 0)
        self.assertGreater(processor.metadata()["peak_limited_windows"], 0)

    def test_qualified_gain_has_same_samples_at_80_and_100ms(self):
        quiet = [0.001 * math.sin(i / 8) for i in range(3200)]
        alternating = [0.001, -0.001] * 320
        pcm = array("f", alternating + quiet + [0] * 960)
        outputs = []
        for count in (1280, 1600):
            gain = InputGain("speech_slew9")
            output = array("f")
            for start in range(0, len(pcm), count):
                output.extend(gain.process(pcm[start : start + count]))
            self.assertEqual(gain.metadata()["clipped_samples"], 0)
            outputs.append(output)
        self.assertEqual(outputs[0], outputs[1])
        self.assertEqual(outputs[0][:640], pcm[:640])
        self.assertGreater(max(outputs[0][2560:3200]), max(pcm[2560:3200]) * 2)
