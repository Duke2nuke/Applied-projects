"""cron-explain: explain a cron expression in plain English and list its
next run times.

Usage:
    python cron_explain.py "0 9 * * MON-FRI"
    python cron_explain.py "*/15 * * * *" --from "2026-12-04 08:00" --count 5
    python cron_explain.py "@daily" --json
    python cron_explain.py "0 0 29 2 *" --count 3

Standard library only. Times are naive local times (the machine's timezone).
"""

import argparse
import json
import sys
from datetime import datetime, timedelta

FIELD_SPECS = [
    # name, min, max, names
    ("minute", 0, 59, {}),
    ("hour", 0, 23, {}),
    ("day of month", 1, 31, {}),
    ("month", 1, 12, {
        "JAN": 1, "FEB": 2, "MAR": 3, "APR": 4, "MAY": 5, "JUN": 6,
        "JUL": 7, "AUG": 8, "SEP": 9, "OCT": 10, "NOV": 11, "DEC": 12,
    }),
    ("day of week", 0, 6, {
        "SUN": 0, "MON": 1, "TUE": 2, "WED": 3,
        "THU": 4, "FRI": 5, "SAT": 6,
    }),  # 7 is accepted as an alias for Sunday (0) in _parse_value.
]

ALIASES = {
    "@yearly": "0 0 1 1 *",
    "@annually": "0 0 1 1 *",
    "@monthly": "0 0 1 * *",
    "@weekly": "0 0 * * 0",
    "@daily": "0 0 * * *",
    "@midnight": "0 0 * * *",
    "@hourly": "0 * * * *",
}

# @reboot has no schedule: it runs once when the daemon starts.
REBOOT = "@reboot"

MONTH_NAMES = ["January", "February", "March", "April", "May", "June",
               "July", "August", "September", "October", "November",
               "December"]
DOW_NAMES = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday",
             "Friday", "Saturday"]

# Brute-force search cap for next-run computation (about 4 years,
# applied per run so sparse schedules like 29 February still work).
MAX_SEARCH_DAYS = 4 * 366


class CronError(ValueError):
    """Raised when a cron expression is invalid."""


def _parse_value(token, spec):
    """Parse one atom of a field: a number or a name."""
    _name, lo, hi, names = spec
    upper = token.upper()
    if upper in names:
        return names[upper]
    if token.lstrip("-").isdigit():
        value = int(token)
        # Day of week allows 7 as an alias for Sunday (0).
        if spec[0] == "day of week" and value == 7:
            return 0
        if not lo <= value <= hi:
            raise CronError(
                f"{spec[0]} value {value} is out of range ({lo}-{hi})")
        return value
    raise CronError(f"invalid {spec[0]} value: {token!r}")


def _parse_field(field, spec):
    """Parse one cron field into a set of matching values.

    Handles '*', '*/n', 'a-b', 'a-b/n', 'a/n', lists ('a,b,c') and names.
    """
    _name, lo, hi, _names = spec
    values = set()
    for part in field.split(","):
        part = part.strip()
        if not part:
            raise CronError(f"empty item in {spec[0]} field: {field!r}")
        if "/" in part:
            base, step_s = part.split("/", 1)
            if not step_s.isdigit() or int(step_s) <= 0:
                raise CronError(
                    f"invalid step in {spec[0]} field: {part!r} "
                    "(step must be a positive number)")
            step = int(step_s)
            if base == "*":
                start, end = lo, hi
            elif "-" in base:
                start_s, end_s = base.split("-", 1)
                start = _parse_value(start_s, spec)
                end = _parse_value(end_s, spec)
            else:
                start = _parse_value(base, spec)
                end = hi
            if start > end:
                raise CronError(
                    f"invalid range in {spec[0]} field: {part!r} "
                    "(start is after end)")
            values.update(range(start, end + 1, step))
        elif part == "*":
            values.update(range(lo, hi + 1))
        elif "-" in part:
            start_s, end_s = part.split("-", 1)
            start = _parse_value(start_s, spec)
            end = _parse_value(end_s, spec)
            if start > end:
                raise CronError(
                    f"invalid range in {spec[0]} field: {part!r} "
                    "(start is after end)")
            values.update(range(start, end + 1))
        else:
            values.add(_parse_value(part, spec))
    if spec[0] == "day of week":
        # 7 is an alias for Sunday (0); fold it so the set stays 0-6.
        values = {0 if v == 7 else v for v in values}
    return frozenset(values)


class CronSchedule:
    """A parsed 5-field cron schedule."""

    def __init__(self, expression, minute, hour, dom, month, dow,
                 dom_star, dow_star):
        self.expression = expression
        self.minute = minute
        self.hour = hour
        self.dom = dom
        self.month = month
        self.dow = dow
        self.dom_star = dom_star
        self.dow_star = dow_star

    def _day_matches(self, when):
        """True if the month and day-of-month/day-of-week rules match."""
        if when.month not in self.month:
            return False
        # Standard cron day rule: if both day-of-month and day-of-week
        # are restricted, the job runs when EITHER matches; if only one
        # is restricted, that one decides; if neither, every day matches.
        dom_match = when.day in self.dom
        dow_match = (when.weekday() + 1) % 7 in self.dow
        if self.dom_star and self.dow_star:
            return True
        if self.dom_star:
            return dow_match
        if self.dow_star:
            return dom_match
        return dom_match or dow_match

    def matches(self, when):
        """True if this schedule fires at the given datetime."""
        if when.minute not in self.minute:
            return False
        if when.hour not in self.hour:
            return False
        return self._day_matches(when)

    def next_runs(self, start, count=5):
        """The next `count` run times strictly after `start`.

        Walks day by day (checking the day rule once per day, then
        emitting that day's matching times in order) instead of stepping
        minute by minute, so sparse schedules such as 29 February are
        fast. Each successive run gets its own ~4-year search window,
        so an impossible schedule (e.g. 31 February) still fails
        loudly instead of looping forever.
        """
        runs = []
        day = start.date()
        days_since_last_run = 0
        while True:
            if days_since_last_run > MAX_SEARCH_DAYS:
                after = runs[-1] if runs else start
                raise CronError(
                    f"no further run found within ~4 years after {after} — "
                    "the schedule may be impossible (e.g. 31 February)")
            midnight = datetime(day.year, day.month, day.day)
            if self._day_matches(midnight):
                for hour in sorted(self.hour):
                    for minute in sorted(self.minute):
                        candidate = midnight + timedelta(hours=hour,
                                                         minutes=minute)
                        if candidate > start:
                            runs.append(candidate)
                            days_since_last_run = 0
                            if len(runs) == count:
                                return runs
            day += timedelta(days=1)
            days_since_last_run += 1


def parse_expression(expression):
    """Parse a cron expression (5 fields, or an @alias) into a schedule."""
    if not isinstance(expression, str) or not expression.strip():
        raise CronError("empty cron expression")
    text = expression.strip()
    if text.lower() == REBOOT:
        raise CronError(
            "@reboot runs once when the cron daemon starts — it has no "
            "recurring schedule to explain or list runs for")
    alias = ALIASES.get(text.lower())
    if alias is not None:
        text = alias
    fields = text.split()
    if len(fields) != 5:
        raise CronError(
            f"expected 5 fields (minute hour day-of-month month "
            f"day-of-week), got {len(fields)} in {expression!r}")
    parsed = []
    for field, spec in zip(fields, FIELD_SPECS):
        parsed.append(_parse_field(field, spec))
    minute, hour, dom, month, dow = parsed
    return CronSchedule(
        expression=expression.strip(),
        minute=minute, hour=hour, dom=dom, month=month, dow=dow,
        dom_star=fields[2] == "*", dow_star=fields[4] == "*")


def _join_words(items):
    """'a, b and c' joining for a list of words."""
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return f"{items[0]} and {items[1]}"
    return ", ".join(items[:-1]) + f" and {items[-1]}"


def _is_contiguous(values, lo, hi):
    """True if `values` is one unbroken range (possibly the whole field)."""
    if not values:
        return False
    ordered = sorted(values)
    return ordered == list(range(ordered[0], ordered[-1] + 1))


def _field_phrase(values, spec, names):
    """Plain-English phrase for one field's value set, or None for '*'."""
    _name, lo, hi, _named = spec
    if values == frozenset(range(lo, hi + 1)):
        return None  # unrestricted: no phrase needed
    ordered = sorted(values)
    if len(ordered) == 1:
        return names[ordered[0]]
    if _is_contiguous(values, lo, hi):
        return f"{names[ordered[0]]} to {names[ordered[-1]]}"
    return _join_words([names[v] for v in ordered])


def _minute_hour_phrase(schedule):
    """The time-of-day part of the explanation."""
    minutes = sorted(schedule.minute)
    hours = sorted(schedule.hour)
    minute_star = schedule.minute == frozenset(range(0, 60))
    hour_star = schedule.hour == frozenset(range(0, 24))
    if minute_star and hour_star:
        return "every minute"
    if minute_star:
        if len(hours) == 1:
            return f"every minute during {hours[0]:02d}:00"
        return f"every minute, at {_join_words([f'{h:02d}:00' for h in hours])}"
    if hour_star:
        if len(minutes) == 1:
            return f"at minute {minutes[0]:02d} of every hour"
        step = _even_step(minutes)
        if step and minutes[0] == 0:
            return f"every {step} minutes"
        return ("at minutes "
                f"{_join_words([f'{m:02d}' for m in minutes])} of every hour")
    if len(minutes) == 1 and len(hours) == 1:
        return f"at {hours[0]:02d}:{minutes[0]:02d}"
    if len(minutes) == 1:
        step = _even_step(hours)
        if step and hours[0] == 0:
            return f"every {step} hours at minute {minutes[0]:02d}"
        return (f"at minute {minutes[0]:02d} past "
                f"{_join_words([f'{h:02d}:00' for h in hours])}")
    # Step-style minutes (e.g. */15) with a single hour, or a list of hours.
    if len(hours) == 1 and _is_contiguous(schedule.minute, 0, 59):
        step = minutes[1] - minutes[0] if len(minutes) > 1 else 1
        if len(minutes) > 1 and all(
                minutes[i + 1] - minutes[i] == step
                for i in range(len(minutes) - 1)):
            return f"every {step} minutes during {hours[0]:02d}:00"
    return (f"at minutes {_join_words([f'{m:02d}' for m in minutes])} "
            f"past {_join_words([f'{h:02d}:00' for h in hours])}")


def explain(schedule):
    """One plain-English sentence describing when the schedule runs."""
    time_part = _minute_hour_phrase(schedule)
    # Month values are 1-12, so index the names by value, not position.
    month_names = {i + 1: name for i, name in enumerate(MONTH_NAMES)}
    month_phrase = _field_phrase(schedule.month, FIELD_SPECS[3], month_names)
    dom_phrase = _field_phrase(schedule.dom, FIELD_SPECS[2],
                               {d: _ordinal(d) for d in range(1, 32)})
    dow_phrase = _field_phrase(schedule.dow, FIELD_SPECS[4], DOW_NAMES)

    parts = [time_part]
    if dom_phrase and dow_phrase and not schedule.dom_star and not schedule.dow_star:
        # Both restricted: standard cron runs on EITHER.
        parts.append(f"on the {dom_phrase} or on {_join_words_plural(dow_phrase)}")
    else:
        if dom_phrase:
            parts.append(f"on the {dom_phrase}")
        if dow_phrase:
            parts.append(f"on {_join_words_plural(dow_phrase)}")
    if month_phrase:
        parts.append(f"in {month_phrase}")
    sentence = ", ".join(parts)
    return sentence[0].upper() + sentence[1:] + "."


def _even_step(ordered):
    """The step if `ordered` is an evenly spaced progression, else None."""
    if len(ordered) < 2:
        return None
    step = ordered[1] - ordered[0]
    if step <= 0:
        return None
    if all(ordered[i + 1] - ordered[i] == step
           for i in range(len(ordered) - 1)):
        return step
    return None


def _join_words_plural(phrase):
    """Pluralise day names in a list phrase: 'Monday and Friday' ->
    'Mondays and Fridays'. A range ('Monday to Friday') stays as-is,
    because 'on Monday to Friday' is already natural."""
    if " to " in phrase:
        return phrase
    out = []
    for token in phrase.split(" "):
        core = token.rstrip(",")
        if core in DOW_NAMES:
            out.append(core + "s" + token[len(core):])
        else:
            out.append(token)
    return " ".join(out)


def _ordinal(n):
    """1 -> '1st', 2 -> '2nd', 3 -> '3rd', 4 -> '4th', 11 -> '11th' ..."""
    if 11 <= n % 100 <= 13:
        suffix = "th"
    else:
        suffix = {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def describe(schedule, start, count=5):
    """Full result dict: expression, explanation, next runs."""
    runs = schedule.next_runs(start, count)
    return {
        "expression": schedule.expression,
        "explanation": explain(schedule),
        "from": start.strftime("%Y-%m-%d %H:%M"),
        "next_runs": [r.strftime("%Y-%m-%d %H:%M %A") for r in runs],
    }


def format_text(result):
    lines = [
        f"Expression: {result['expression']}",
        f"Runs:       {result['explanation']}",
        f"Next runs (from {result['from']}):",
    ]
    for run in result["next_runs"]:
        lines.append(f"  {run}")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Explain a cron expression in plain English and "
                    "list its next run times.")
    parser.add_argument("expression",
                        help='cron expression, e.g. "0 9 * * MON-FRI" '
                             'or an alias such as @daily')
    parser.add_argument("--from", dest="from_time", default=None,
                        help='start time "YYYY-MM-DD HH:MM" '
                             "(default: now)")
    parser.add_argument("--count", type=int, default=5,
                        help="how many next runs to list (default 5)")
    parser.add_argument("--json", action="store_true",
                        help="print the result as JSON")
    args = parser.parse_args(argv)

    if args.count < 1:
        print("error: --count must be at least 1", file=sys.stderr)
        return 2
    if args.from_time:
        try:
            start = datetime.strptime(args.from_time, "%Y-%m-%d %H:%M")
        except ValueError:
            print('error: --from must look like "2026-12-04 08:00"',
                  file=sys.stderr)
            return 2
    else:
        start = datetime.now()

    try:
        schedule = parse_expression(args.expression)
        result = describe(schedule, start, args.count)
    except CronError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(format_text(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
