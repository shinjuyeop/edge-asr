"""과거 75°C 정책과 새 경고/중단 경계·실제 제한 우선·외부 제한 확인을 모의 검사한다."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, call, patch

from edge_asr import thermal
from edge_asr.thermal import policy_settings, rejection, temperature_warning
from edge_asr.tools.probes import thermal as guard

COOL = {"temperature_mc": 52000, "cpu0_freq_khz": 2400000, "current_limits": 0, "history_limits": 0}
LIMITS = "Max address space         4294967296           4294967296           bytes\n"


class ThermalPolicyTests(unittest.TestCase):
    def test_sustained_rejects_storage_regressions_and_keeps_thermal_limit(self):
        healthy = {"kernel_storage_errors": [], "free_bytes": 3 * 1024**3, "log_bytes": 0}
        self.assertIsNone(guard.storage_rejection(healthy))
        for change in (
            {"kernel_storage_errors": ["I/O error"]},
            {"free_bytes": 0},
            {"log_bytes": 4 * 1024**3},
        ):
            self.assertIsNotNone(guard.storage_rejection({**healthy, **change}))
        self.assertEqual(policy_settings("sustained")["stop_mc"], 80000)
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "run"
            with self.assertRaises(ValueError):
                guard.run(
                    out.parent, out, ["false"], temperature_policy="sustained", timeout_s=14401
                )
            self.assertFalse(out.exists())

    def test_skipping_temperature_admission_is_explicit_operational_only(self):
        hot = {**COOL, "temperature_mc": 86000, "current_limits": 14, "history_limits": 14}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaises(ValueError):
                guard.run(root, root / "bad", ["false"], skip_temperature_admission=True)
            self.assertFalse((root / "bad").exists())
            child = Mock()
            child.poll.return_value = 0
            child.wait.return_value = 0
            with (
                patch.object(guard, "admit") as admission,
                patch.object(guard, "sample", return_value=hot),
                patch.object(guard.subprocess, "Popen", return_value=child),
                patch.object(guard, "terminate"),
            ):
                guard.run(
                    root,
                    root / "hot",
                    ["fixture"],
                    temperature_policy="operational",
                    skip_temperature_admission=True,
                )
            admission.assert_not_called()
            receipt = json.loads((root / "hot/execution.json").read_text())
            self.assertEqual(receipt["before"], hot)
            self.assertIsNone(receipt["policy"]["admission_mc"])
            self.assertIsNone(receipt["policy"]["stop_mc"])
            self.assertEqual(receipt["policy"]["temperature_admission"], "observe_only")
            self.assertFalse(receipt["operational_valid"])

    def test_observe_only_temperature_still_rejects_voltage_before_launch(self):
        hot = {**COOL, "temperature_mc": 86000, "current_limits": 15, "history_limits": 15}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with (
                patch.object(guard, "sample", return_value=hot),
                patch.object(guard.subprocess, "Popen") as launch,
            ):
                self.assertEqual(
                    guard.run(
                        root,
                        root / "bad",
                        ["fixture"],
                        temperature_policy="operational",
                        skip_temperature_admission=True,
                    ),
                    1,
                )
            launch.assert_not_called()
            receipt = json.loads((root / "bad/execution.json").read_text())
            self.assertIn("current_undervoltage", receipt["error"])

    def test_60_degree_admission_is_explicit_operational_only_and_recorded(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for value, policy in (
                (True, "operational"),
                (59999, "operational"),
                (60000, "legacy75"),
                (60000, "warn75-stop80"),
            ):
                with self.assertRaises(ValueError):
                    guard.run(
                        root, root / "bad", ["false"], temperature_policy=policy, admission_mc=value
                    )
                self.assertFalse((root / "bad").exists())
            warm = {**COOL, "temperature_mc": 55650}
            child = Mock()
            child.poll.return_value = 0
            child.wait.return_value = 0
            with (
                patch.object(guard, "admit", return_value=warm) as admission,
                patch.object(guard, "sample", return_value=warm),
                patch.object(guard.subprocess, "Popen", return_value=child),
                patch.object(guard, "terminate"),
            ):
                # 실제 PID 제한이 확인되지 않으면 온도 조건을 만족해도 성공이 아니다.
                self.assertEqual(
                    guard.run(
                        root,
                        root / "warm",
                        ["fixture"],
                        temperature_policy="operational",
                        admission_mc=60000,
                    ),
                    1,
                )
            admission.assert_called_once_with(root / "warm", max_temperature_mc=60000)
            receipt = json.loads((root / "warm/execution.json").read_text())
            self.assertEqual(receipt["before"], warm)
            self.assertEqual(receipt["policy"]["admission_mc"], 60000)
            self.assertEqual(receipt["policy"]["admission_consecutive"], 3)
            self.assertEqual(receipt["policy"]["address_space_bytes"], 4294967296)
            self.assertFalse(receipt["control_valid"])
            self.assertFalse(receipt["operational_valid"])

    def test_admission_uses_real_samples_and_resets_streak_on_current_limit(self):
        values = [
            {**COOL, "temperature_mc": 60001},
            {**COOL, "temperature_mc": 55650},
            {**COOL, "temperature_mc": 55650, "current_limits": 1},
            {**COOL, "temperature_mc": 55100},
            {**COOL, "temperature_mc": 56000},
            {**COOL, "temperature_mc": 60000},
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            with (
                patch.object(guard, "sample", side_effect=values),
                patch.object(guard.time, "sleep"),
            ):
                self.assertEqual(guard.admit(path, max_temperature_mc=60000), values[-1])
            self.assertEqual(
                [json.loads(r) for r in (path / "admission.jsonl").read_text().splitlines()], values
            )

    def test_extended_timeout_is_bounded_explicit_and_preserves_legacy_default(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for seconds, policy in (
                (0, "operational"),
                (2101, "operational"),
                (True, "operational"),
                (900, "legacy75"),
                (1801, "warn75-stop80"),
            ):
                with self.assertRaises(ValueError):
                    guard.run(
                        root, root / "bad", ["false"], temperature_policy=policy, timeout_s=seconds
                    )
                self.assertFalse((root / "bad").exists())
            for seconds in (600, 2100):
                child = Mock()
                child.poll.return_value = 0
                child.wait.return_value = 0
                with (
                    patch.object(guard, "admit", return_value=COOL),
                    patch.object(guard, "sample", return_value=COOL),
                    patch.object(guard.subprocess, "Popen", return_value=child) as launch,
                    patch.object(guard, "terminate"),
                ):
                    kwargs = {} if seconds == 600 else {"timeout_s": seconds}
                    guard.run(
                        root,
                        root / str(seconds),
                        ["fixture"],
                        temperature_policy="operational",
                        **kwargs,
                    )
                command = launch.call_args.args[0]
                self.assertIn(f"{seconds}s", command)
                self.assertIn("--as=4294967296", command)
                self.assertEqual(
                    json.loads((root / str(seconds) / "execution.json").read_text())["policy"][
                        "timeout_s"
                    ],
                    seconds,
                )

    def test_extended_control_run_keeps_temperature_stop_and_measures_actual_clock(self):
        hot = {**COOL, "temperature_mc": 80000, "arm_clock_hz": 1500000000}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            child = Mock()
            child.poll.return_value = None
            child.wait.return_value = 0
            with (
                patch.object(guard, "admit", return_value=COOL),
                patch.object(guard, "sample", side_effect=[hot, hot]) as samples,
                patch.object(guard.subprocess, "Popen", return_value=child) as launch,
                patch.object(guard, "terminate") as stop,
            ):
                self.assertEqual(
                    guard.run(
                        root,
                        root / "controlled",
                        ["fixture"],
                        temperature_policy="warn75-stop80",
                        timeout_s=1800,
                    ),
                    1,
                )
            self.assertIn("1800s", launch.call_args.args[0])
            self.assertIn("--as=4294967296", launch.call_args.args[0])
            self.assertTrue(stop.called)
            self.assertEqual(samples.call_args_list, [call(measure_arm_clock=True)] * 2)
            receipt = json.loads((root / "controlled/execution.json").read_text())
            self.assertEqual(receipt["status"], "control_rejected")
            self.assertEqual(receipt["rejection"], "temperature_limit")
            self.assertFalse(receipt["control_valid"])
            self.assertEqual(receipt["policy"]["warn_mc"], 75000)
            self.assertEqual(receipt["policy"]["stop_mc"], 80000)

    def setUp(self):
        self.git = patch.object(guard.subprocess, "check_output", return_value="fixture\n")
        self.git.start()
        self.addCleanup(self.git.stop)

    def test_legacy_default_and_new_boundaries_are_distinct(self):
        self.assertEqual(policy_settings(), {"warn_mc": None, "stop_mc": 75000, "interval_s": 1})
        new = policy_settings("warn75-stop80")
        self.assertFalse(temperature_warning({**COOL, "temperature_mc": 74999}, new["warn_mc"]))
        self.assertTrue(temperature_warning({**COOL, "temperature_mc": 75000}, new["warn_mc"]))
        self.assertFalse(temperature_warning({}, new["warn_mc"]))
        self.assertEqual(rejection({**COOL, "temperature_mc": 75000}), "temperature_limit")
        self.assertIsNone(
            rejection({**COOL, "temperature_mc": 79999}, max_temperature_mc=new["stop_mc"])
        )
        self.assertEqual(
            rejection({**COOL, "temperature_mc": 80000}, max_temperature_mc=new["stop_mc"]),
            "temperature_limit",
        )
        new["stop_mc"] = 99000
        self.assertEqual(policy_settings("warn75-stop80")["stop_mc"], 80000)

    def test_unknown_policy_does_not_create_output(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "run"
            with self.assertRaises(ValueError):
                guard.run(Path(directory), out, ["false"], temperature_policy="stop100")
            self.assertFalse(out.exists())

    def test_actual_arm_clock_is_optional_and_does_not_replace_sysfs_frequency(self):
        for output, expected in (("frequency(0)=1500000000", 1500000000), ("bad", None)):
            with (
                self.subTest(output=output),
                patch.object(
                    thermal.subprocess,
                    "run",
                    side_effect=[
                        Mock(returncode=0, stdout="throttled=0x40004"),
                        Mock(returncode=0, stdout=output),
                    ],
                ),
                patch.object(Path, "read_text", return_value="2400000"),
            ):
                row = thermal.sample(measure_arm_clock=True)
                self.assertEqual(row["arm_clock_hz"], expected)
                self.assertEqual(row["cpu0_freq_khz"], 2400000)
                self.assertEqual(row["current_limits"], 4)
                self.assertEqual(row["history_limits"], 4)

    def test_operational_allows_thermal_limits_but_not_voltage_or_missing_data(self):
        settings = policy_settings("operational")
        self.assertIsNone(settings["stop_mc"])
        hot = {**COOL, "temperature_mc": 86000, "current_limits": 14, "history_limits": 14}
        self.assertTrue(temperature_warning(hot, settings["warn_mc"]))
        for row, expected in (
            (hot, None),
            ({**hot, "current_limits": 15}, "current_undervoltage"),
            ({**hot, "history_limits": 15}, "new_undervoltage_history"),
            ({**hot, "cpu0_freq_khz": None}, "telemetry_unavailable"),
        ):
            with self.subTest(row=row):
                self.assertEqual(
                    rejection(row, max_temperature_mc=None, allow_thermal_limits=True), expected
                )
        self.assertIsNone(
            rejection(
                {**hot, "history_limits": 15},
                initial_history=1,
                max_temperature_mc=None,
                allow_thermal_limits=True,
            )
        )

    def test_operational_unverified_limits_do_not_pass_even_when_child_exits_zero(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            out = root / "run"
            child = Mock()
            child.poll.return_value = 0
            child.wait.return_value = 0
            with (
                patch.object(guard, "admit", return_value=COOL),
                patch.object(guard, "sample", return_value=COOL),
                patch.object(guard.subprocess, "Popen", return_value=child),
                patch.object(guard, "terminate"),
            ):
                self.assertEqual(
                    guard.run(root, out, ["mock"], temperature_policy="operational"), 1
                )
            receipt = json.loads((out / "execution.json").read_text())
            self.assertEqual(receipt["status"], "failed_or_unverified")
            self.assertFalse(receipt["control_valid"])
            self.assertFalse(receipt["operational_valid"])

    def test_warning_allows_completion_only_with_verified_process_limits(self):
        for policy in ("warn75-stop80", "operational"):
            with self.subTest(policy=policy):
                self.check_warning_completion(policy)

    def check_warning_completion(self, policy):
        operational = policy == "operational"
        observed = (
            {**COOL, "temperature_mc": 86000, "current_limits": 14, "history_limits": 14}
            if operational
            else {**COOL, "temperature_mc": 76550}
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            out = root / "run"
            child = Mock()
            child.poll.side_effect = [None, 0]
            child.wait.return_value = 0
            original_read = Path.read_text

            def read(path, *args, **kwargs):
                return (
                    LIMITS
                    if str(path) == "/proc/98765/limits"
                    else original_read(path, *args, **kwargs)
                )

            def launch(*args, **kwargs):
                (out / "worker.json").write_text(json.dumps({"process_id": 98765}))
                return child

            with (
                patch.object(guard, "admit", return_value=COOL),
                patch.object(guard, "sample", side_effect=[observed, COOL]),
                patch.object(guard.subprocess, "Popen", side_effect=launch),
                patch.object(guard, "terminate"),
                patch.object(guard, "thread_snapshot", return_value={"threads": {}}),
                patch.object(guard.time, "sleep") as sleep,
                patch.object(Path, "read_text", read),
            ):
                self.assertEqual(guard.run(root, out, ["mock"], temperature_policy=policy), 0)
            receipt = json.loads((out / "execution.json").read_text())
            warnings = [json.loads(x) for x in (out / "warnings.jsonl").read_text().splitlines()]
            self.assertEqual(receipt["control_valid"], not operational)
            if operational:
                self.assertTrue(receipt["operational_valid"])
                self.assertEqual(receipt["evaluation_scope"], "operational_sustained_load")
                self.assertTrue(receipt["policy"]["allow_thermal_limits"])
                self.assertEqual(receipt["policy"]["firmware_thermal_protection"], "unchanged")
            self.assertTrue(receipt["limit_verified"])
            self.assertEqual(receipt["warnings"]["sample_count"], 1)
            self.assertEqual(receipt["warnings"]["first_sample"], observed)
            self.assertEqual(warnings[0]["phase"], "monitor")
            self.assertEqual(receipt["policy"]["name"], policy)
            self.assertEqual(receipt["policy"]["stop_mc"], None if operational else 80000)
            sleep.assert_called_once_with(1 if operational else 0.25)

    def test_80_degrees_current_history_and_missing_telemetry_always_stop(self):
        samples = [
            ({**COOL, "temperature_mc": 80000}, "temperature_limit"),
            ({**COOL, "current_limits": 4}, "current_throttling_or_voltage_limit"),
            ({**COOL, "history_limits": 1}, "new_limit_history_since_admission"),
            ({**COOL, "cpu0_freq_khz": None}, "telemetry_unavailable"),
        ]
        for row, reason in samples:
            with self.subTest(reason=reason), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                out = root / "run"
                child = Mock()
                child.poll.return_value = None
                child.wait.return_value = -15
                with (
                    patch.object(guard, "admit", return_value=COOL),
                    patch.object(guard, "sample", return_value=row),
                    patch.object(guard.subprocess, "Popen", return_value=child),
                    patch.object(guard, "terminate") as terminate,
                ):
                    self.assertEqual(
                        guard.run(root, out, ["mock"], temperature_policy="warn75-stop80"), 1
                    )
                receipt = json.loads((out / "execution.json").read_text())
                self.assertEqual(receipt["status"], "control_rejected")
                self.assertEqual(receipt["rejection"], reason)
                self.assertFalse(receipt["control_valid"])
                self.assertTrue(terminate.called)

    def test_final_after_sample_can_reject_completed_child(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            out = root / "run"
            child = Mock()
            child.poll.return_value = 0
            child.wait.return_value = 0
            with (
                patch.object(guard, "admit", return_value=COOL),
                patch.object(guard, "sample", return_value={**COOL, "temperature_mc": 80000}),
                patch.object(guard.subprocess, "Popen", return_value=child),
                patch.object(guard, "terminate"),
            ):
                self.assertEqual(
                    guard.run(root, out, ["mock"], temperature_policy="warn75-stop80"), 1
                )
            receipt = json.loads((out / "execution.json").read_text())
            self.assertEqual(receipt["rejection"], "temperature_limit")
            self.assertEqual(json.loads((out / "warnings.jsonl").read_text())["phase"], "after")


if __name__ == "__main__":
    unittest.main()
