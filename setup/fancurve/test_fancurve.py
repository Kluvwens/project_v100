"""Offline fan loop tests. No signal handlers, filesystem writes or hardware access."""
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import fancurve as fan
import fanctl


class Done(BaseException):
    pass


class FanTests(unittest.TestCase):
    def run_loop(self, reports, override=None, temperature=40):
        now, statuses = [100], []
        ctl = Mock(rpm=[4000] * fan.arctic.NUM, duty=[0] * fan.arctic.NUM)
        reports = iter(reports)

        def poll(_):
            try:
                ctl.status_time = now[0] - next(reports)
            except StopIteration:
                raise Done()

        ctl.poll.side_effect = poll
        clock = SimpleNamespace(time=lambda: now[0], monotonic=lambda: now[0],
                                sleep=lambda t: now.__setitem__(0, now[0] + t))
        temps = lambda ids: {key: {"max": temperature} for key in ids}
        with patch.multiple(fan, signal=Mock(), read_temps=temps, time=clock,
                            manual_override=lambda *_: override, log=Mock(), notify=Mock(),
                            write_status=statuses.append), patch.object(fan.arctic, "Controller", return_value=ctl):
            with self.assertRaises(Done):
                fan.main()
        return statuses, ctl

    def test_stale_feedback_overrides_manual(self):
        rows, ctl = self.run_loop([0, 11], {"duty": {"1": 35}})
        self.assertEqual(rows[0]["cards"]["32GB"]["duties"], [35, 30])
        self.assertIsNone(rows[1]["rpm"])
        self.assertIsNone(rows[1]["override"])
        for card in rows[1]["cards"].values():
            self.assertEqual(card["duties"], [100, 100])
        self.assertEqual(ctl.set.call_count, 2)

    def test_duty_drift_reapplied(self):
        rows, ctl = self.run_loop([0, 0])
        self.assertEqual(rows[0]["duty"], rows[1]["duty"])
        self.assertEqual(ctl.set.call_count, 2)

    def test_overheated_ignores_override(self):
        rows, _ = self.run_loop([0], {"duty": {"all": 10}}, 83)
        self.assertEqual(rows[0]["cards"]["16GB"]["duties"], [100, 100])

    def test_partial_sensor_data(self):
        data = "a, 40, N/A\nb, 30, 45\nc, 0, 60\n"
        with patch.object(fan.subprocess, "run", return_value=SimpleNamespace(stdout=data)):
            self.assertEqual(fan.read_temps(), {"b": {"gpu": 30, "hbm": 45, "max": 45}})

    def test_bad_inputs(self):
        with self.assertRaises(ValueError):
            fanctl.write_override(40, 1, "test", [0])
        cfg = fan.load_json(fan.CONFIG)
        cfg["cards"]["16GB"]["channels"] = [1]
        with self.assertRaises(ValueError):
            fan.validate_config(cfg)

    def test_any_port_by_hand_and_live_rewiring(self):
        with patch.object(fanctl, "OVERRIDE", fanctl.OVERRIDE + ".test"):
            try:
                fanctl.write_override(40, 1, "test", [3])  # not in fancurve.json yet
                ov = fan.load_json(fanctl.OVERRIDE)
                with patch.object(fan, "OVERRIDE", fanctl.OVERRIDE):
                    self.assertEqual(fan.manual_override(ov["until"] - 30), ov)
            finally:
                fanctl.clear_override()
        new = fan.load_json(fan.CONFIG)
        new["cards"]["16GB"]["channels"], new["down_hold_s"] = [3, 4], 0
        configs, stat = iter([fan.load_json(fan.CONFIG), new]), iter([1, 2])
        with patch.object(fan, "load_json", lambda _: next(configs)), \
                patch.object(fan.os, "stat", lambda _: SimpleNamespace(st_mtime=next(stat))):
            rows, _ = self.run_loop([0, 0])
        self.assertEqual([r["cards"]["16GB"]["channels"] for r in rows], [[6, 7], [3, 4]])
        self.assertEqual([rows[1]["duty"][p - 1] for p in (3, 4, 6, 7)], [30, 30, 0, 0])

    def test_heartbeat_without_feedback(self):
        rows, _ = self.run_loop([0, 11])
        with patch.object(fanctl, "time", SimpleNamespace(time=lambda: 102, monotonic=lambda: 102)):
            self.assertTrue(fanctl.healthy(rows[0]))
            self.assertFalse(fanctl.healthy(rows[1]))
            self.assertFalse(fanctl.healthy(dict(rows[0], feedback_age=11)))
            self.assertFalse(fanctl.healthy({}))

    def test_failsafe_waits_for_stale_status(self):
        rows, _ = self.run_loop([0])  # written at 100
        for wall, mono, want in [(112, 112, True), (189, 189, True), (191, 191, False),
                                 (99, 101, True),     # clock set back
                                 (9000, 101, False),  # left over from before a reboot
                                 (101, 5, False)]:
            with self.subTest(wall=wall, mono=mono), \
                    patch.object(fanctl, "time", SimpleNamespace(time=lambda: wall, monotonic=lambda: mono)):
                self.assertEqual(fanctl.healthy(rows[0]), want)


if __name__ == "__main__":
    unittest.main()
