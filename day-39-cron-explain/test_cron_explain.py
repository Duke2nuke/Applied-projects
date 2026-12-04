"""Tests for cron_explain.py — run with: python -m unittest test_cron_explain -v"""

import unittest
from datetime import datetime

from cron_explain import CronError, explain, parse_expression


def _runs(expr, start, count=5):
    return parse_expression(expr).next_runs(start, count)


def _dt(text):
    return datetime.strptime(text, "%Y-%m-%d %H:%M")


class TestParsing(unittest.TestCase):
    def test_star_fields(self):
        sched = parse_expression("* * * * *")
        self.assertEqual(len(sched.minute), 60)
        self.assertEqual(len(sched.hour), 24)
        self.assertEqual(len(sched.dom), 31)
        self.assertEqual(len(sched.month), 12)
        self.assertEqual(len(sched.dow), 7)

    def test_names(self):
        sched = parse_expression("0 9 * * MON-FRI")
        self.assertEqual(sorted(sched.dow), [1, 2, 3, 4, 5])
        sched = parse_expression("0 0 1 JAN,JUN *")
        self.assertEqual(sorted(sched.month), [1, 6])

    def test_sunday_is_0_and_7(self):
        self.assertEqual(sorted(parse_expression("0 0 * * 0").dow), [0])
        self.assertEqual(sorted(parse_expression("0 0 * * 7").dow), [0])
        self.assertEqual(sorted(parse_expression("0 0 * * SUN").dow), [0])

    def test_steps(self):
        sched = parse_expression("*/15 * * * *")
        self.assertEqual(sorted(sched.minute), [0, 15, 30, 45])
        sched = parse_expression("0 0-23/2 * * *")
        self.assertEqual(sorted(sched.hour),
                         [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22])
        sched = parse_expression("10/20 * * * *")
        self.assertEqual(sorted(sched.minute), [10, 30, 50])

    def test_lists_and_ranges(self):
        sched = parse_expression("0,30 9,17 * * *")
        self.assertEqual(sorted(sched.minute), [0, 30])
        self.assertEqual(sorted(sched.hour), [9, 17])

    def test_aliases(self):
        self.assertEqual(parse_expression("@daily").expression, "@daily")
        daily = parse_expression("@daily")
        self.assertEqual(sorted(daily.minute), [0])
        self.assertEqual(sorted(daily.hour), [0])
        hourly = parse_expression("@hourly")
        self.assertEqual(sorted(hourly.minute), [0])
        self.assertEqual(len(hourly.hour), 24)
        weekly = parse_expression("@weekly")
        self.assertEqual(sorted(weekly.dow), [0])

    def test_reboot_rejected_with_helpful_message(self):
        with self.assertRaises(CronError) as ctx:
            parse_expression("@reboot")
        self.assertIn("no recurring schedule", str(ctx.exception))

    def test_wrong_field_count(self):
        with self.assertRaises(CronError):
            parse_expression("0 9 * *")
        with self.assertRaises(CronError):
            parse_expression("0 9 * * * *")

    def test_out_of_range(self):
        with self.assertRaises(CronError):
            parse_expression("60 * * * *")
        with self.assertRaises(CronError):
            parse_expression("* 24 * * *")
        with self.assertRaises(CronError):
            parse_expression("* * 0 * *")
        with self.assertRaises(CronError):
            parse_expression("* * * 13 *")

    def test_bad_tokens(self):
        with self.assertRaises(CronError):
            parse_expression("* * * FOO *")
        with self.assertRaises(CronError):
            parse_expression("*/0 * * * *")
        with self.assertRaises(CronError):
            parse_expression("9-5 * * * *")  # reversed range
        with self.assertRaises(CronError):
            parse_expression("")

    def test_case_insensitive_names(self):
        sched = parse_expression("0 9 * * mon-fri")
        self.assertEqual(sorted(sched.dow), [1, 2, 3, 4, 5])


class TestExplanation(unittest.TestCase):
    def test_weekday_morning(self):
        self.assertEqual(explain(parse_expression("0 9 * * MON-FRI")),
                         "At 09:00, on Monday to Friday.")

    def test_every_15_minutes(self):
        self.assertEqual(explain(parse_expression("*/15 * * * *")),
                         "Every 15 minutes.")

    def test_daily_midnight(self):
        self.assertEqual(explain(parse_expression("@daily")),
                         "At 00:00.")

    def test_monthly(self):
        self.assertEqual(explain(parse_expression("30 2 1 * *")),
                         "At 02:30, on the 1st.")

    def test_leap_day(self):
        self.assertEqual(explain(parse_expression("0 0 29 2 *")),
                         "At 00:00, on the 29th, in February.")

    def test_every_minute(self):
        self.assertEqual(explain(parse_expression("* * * * *")),
                         "Every minute.")

    def test_list_of_weekdays(self):
        self.assertEqual(explain(parse_expression("0 12 * * MON,WED,FRI")),
                         "At 12:00, on Mondays, Wednesdays and Fridays.")

    def test_dom_and_dow_both_restricted_means_either(self):
        # "0 9 1 * MON" runs on the 1st AND on every Monday (cron OR rule).
        self.assertEqual(explain(parse_expression("0 9 1 * MON")),
                         "At 09:00, on the 1st or on Mondays.")

    def test_every_two_hours(self):
        self.assertEqual(explain(parse_expression("0 */2 * * *")),
                         "Every 2 hours at minute 00.")

    def test_month_list(self):
        self.assertEqual(explain(parse_expression("0 0 1 JAN,JUN *")),
                         "At 00:00, on the 1st, in January and June.")


class TestNextRuns(unittest.TestCase):
    def test_weekday_morning_skips_weekend(self):
        # 2026-12-04 is a Friday.
        runs = _runs("0 9 * * MON-FRI", _dt("2026-12-04 08:00"), 5)
        self.assertEqual([r.strftime("%Y-%m-%d %H:%M") for r in runs], [
            "2026-12-04 09:00", "2026-12-07 09:00", "2026-12-08 09:00",
            "2026-12-09 09:00", "2026-12-10 09:00"])

    def test_strictly_after_start(self):
        # Starting exactly at a run time: the next run is the following one.
        runs = _runs("0 9 * * *", _dt("2026-12-04 09:00"), 1)
        self.assertEqual(runs[0], _dt("2026-12-05 09:00"))

    def test_every_15_minutes(self):
        runs = _runs("*/15 * * * *", _dt("2026-12-04 08:07"), 3)
        self.assertEqual([r.strftime("%H:%M") for r in runs],
                         ["08:15", "08:30", "08:45"])

    def test_leap_day_next_run_is_2028(self):
        runs = _runs("0 0 29 2 *", _dt("2026-12-04 08:00"), 1)
        self.assertEqual(runs[0], _dt("2028-02-29 00:00"))

    def test_dom_dow_or_rule(self):
        # Runs on the 1st of the month AND on every Monday.
        # Dec 2026: Mon 7th is a Monday, Tue 1st Dec is the 1st.
        runs = _runs("0 9 1 * MON", _dt("2026-11-30 08:00"), 4)
        self.assertEqual([r.strftime("%Y-%m-%d %A") for r in runs], [
            "2026-11-30 Monday", "2026-12-01 Tuesday",
            "2026-12-07 Monday", "2026-12-14 Monday"])

    def test_dom_only_ignores_dow_star(self):
        runs = _runs("0 9 15 * *", _dt("2026-12-04 08:00"), 2)
        self.assertEqual([r.strftime("%Y-%m-%d") for r in runs],
                         ["2026-12-15", "2027-01-15"])

    def test_month_boundary(self):
        runs = _runs("0 0 1 * *", _dt("2026-12-31 12:00"), 1)
        self.assertEqual(runs[0], _dt("2027-01-01 00:00"))

    def test_impossible_schedule_raises(self):
        # 31 February never happens.
        with self.assertRaises(CronError):
            _runs("0 0 31 2 *", _dt("2026-12-04 08:00"), 1)
if __name__ == "__main__":
    unittest.main()
