"""Undervisited Radar: rank the games likeliest to break out.

Approach, fitted on the twelve public practice snapshots:

* Each game's daily visits are treated as a noisy growth process. A
  robust (Theil-Sen) straight line is fitted to log(1 + daily visits)
  over the game's active days, so a couple of wild days cannot bend
  the trend. The recent level is the median of the last three
  non-outlier days.
* One-day spikes are the trap in this data: a game can jump 30x in a
  day and then fade over the next few days. No practice breakout ever
  jumps more than 3x in a single day, so a series is cut just before
  its first >3x jump (from a base above 50) that then decays; the
  game is then judged on its quiet baseline alone.
* New launches (two or fewer active days, or released within two
  days) have no trend to fit, so they are scored flat at their
  observed level instead of being given an invented growth rate.
* The fitted growth rate is capped, and the cap rises smoothly with
  the platform drift: in a fast week the whole platform lifts every
  game's growth, so faster fitted rates are believable there, while
  in a slow week the cap stays low. Session length stretches the
  rate a little, because longer sessions are the staying-power
  signal that separated breakouts from look-alikes in the practice
  weeks. Growth is then assumed to run for twenty days and flatten;
  the projected final total is the snapshot visits plus the
  projected next thirty days of daily visits.
* Only games whose projected final total reaches 150,000 are picked,
  at most ten, best first.
* A week-level guard handles weeks where nothing breaks out. The
  platform drift is measured on the established games (25,000 visits
  or more): their second-week daily visits over their first-week
  daily visits. When the platform is drifting down (drift below 1)
  and fewer than three games project above the bar, the week looks
  like a no-breakout week, so the answer is the empty list: on such
  a week any pick scores zero, while the empty list scores one.

The program is deterministic: no randomness, no network, no clock.
"""

import json
import math
import os
import statistics
import sys

ELIGIBLE_MAX_VISITS = 25000
BREAKOUT_TARGET = 100000
PICK_BAR = 150000
GROWTH_DAYS = 20
FORECAST_DAYS = 30
MAX_PICKS = 10


def median(values):
    return statistics.median(values)


def theil_sen_slope(xs, ys):
    """Median of all pairwise slopes: robust to a few wild days."""
    slopes = []
    n = len(xs)
    for i in range(n):
        xi, yi = xs[i], ys[i]
        for j in range(i + 1, n):
            slopes.append((ys[j] - yi) / (xs[j] - xi))
    if not slopes:
        return 0.0
    slopes.sort()
    return slopes[len(slopes) // 2]


def truncate_spike(daily):
    """Cut a series just before its first spike that then fades.

    A spike is a single-day jump of more than 3x from a base above 50
    daily visits, after which the visits fall back (or the jump is on
    the final day, so no recovery is visible). A level shift that
    holds is left alone.
    """
    for i in range(1, len(daily)):
        if daily[i - 1] > 50 and daily[i] > 3.0 * daily[i - 1]:
            after = daily[i + 1:i + 4]
            if not after:
                return daily[:i]
            if max(after) < 0.75 * daily[i]:
                return daily[:i]
            if after[-1] < 0.5 * daily[i]:
                return daily[:i]
    return daily


def robust_trend(daily):
    """Theil-Sen slope of log(1 + visits) and the outlier day indices.

    Returns (slope, intercept, outlier_day_indices). Only days with
    visits above zero take part in the fit.
    """
    pts = [(i, math.log(v + 1.0)) for i, v in enumerate(daily) if v > 0]
    if len(pts) < 2:
        return 0.0, 0.0, set()
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    slope = theil_sen_slope(xs, ys)
    intercept = median([y - slope * x for x, y in pts])
    outliers = set()
    for k, (x, y) in enumerate(pts):
        if y - (intercept + slope * x) > math.log(2.5):
            outliers.add(x)
    return slope, intercept, outliers


def project_final(game, growth_cap):
    """Projected total visits 30 days after the snapshot."""
    daily = truncate_spike(game["daily_visits"])
    active = [v for v in daily if v > 0]
    if not active:
        return 0.0
    slope, intercept, outliers = robust_trend(daily)
    recent = [daily[i] for i in range(max(0, len(daily) - 3), len(daily))
              if daily[i] > 0 and i not in outliers]
    if recent:
        level = median(recent)
    else:
        level = math.exp(intercept + slope * (len(daily) - 1)) - 1.0
    if len(active) <= 2 or game.get("days_since_release", 99) <= 2:
        # A brand-new launch has no trend to fit; score it flat at
        # the level it has actually shown.
        slope = 0.0
        level = median(active)
    else:
        slope = min(max(slope, -0.03), growth_cap)
    # Staying power: longer average sessions stretch the growth rate.
    session = game.get("avg_session_min") or 0.0
    persist = 1.0 + 0.3 * min(session / 20.0, 1.5)
    rate = slope * persist
    total = 0.0
    current = max(level, 0.0)
    for day in range(1, FORECAST_DAYS + 1):
        if day <= GROWTH_DAYS:
            current *= 1.0 + rate
        total += current
    return game["visits"] + total


def platform_drift(games):
    """Second-week over first-week daily visits of established games.

    Established games (25,000 visits or more) are not candidates, so
    their drift measures the platform's week, not any one game.
    """
    established = [g for g in games if g["visits"] >= ELIGIBLE_MAX_VISITS]
    if not established:
        established = games
    first = 0
    second = 0
    for g in established:
        d = g["daily_visits"]
        half = len(d) // 2
        first += sum(d[:half])
        second += sum(d[half:])
    if first <= 0:
        return 1.0
    return second / first


def rank_games(snapshot):
    games = snapshot.get("games", [])
    drift = platform_drift(games)
    # In a fast week the platform lifts every game's growth, so the
    # cap on the fitted rate rises smoothly with the drift: 0.10 at
    # a flat platform, up to 0.16 when the platform is up 40%.
    growth_cap = 0.10 + 0.06 * min(max((drift - 1.0) / 0.4, 0.0), 1.0)
    scored = []
    for game in games:
        if game["visits"] >= ELIGIBLE_MAX_VISITS:
            continue
        projected = project_final(game, growth_cap)
        scored.append((projected, game["id"]))
    scored.sort(key=lambda item: (-item[0], item[1]))
    strong = sum(1 for value, _ in scored if value >= PICK_BAR)
    if drift < 1.0 and strong < 3:
        # A weak, drifting-down week with almost no strong candidate
        # is a week where nothing breaks out: answer empty.
        return []
    return [gid for value, gid in scored[:MAX_PICKS] if value >= PICK_BAR]


def find_input():
    """Locate the snapshot file: argv, then the single file in /input."""
    if len(sys.argv) > 1:
        return sys.argv[1], None
    for base in ("/input", "input"):
        if os.path.isdir(base):
            names = sorted(n for n in os.listdir(base) if n.endswith(".in"))
            if names:
                return os.path.join(base, names[0]), names[0][:-3]
    return None, None


def main():
    in_path, case_id = find_input()
    if in_path is None:
        return 1
    with open(in_path, "r", encoding="utf-8") as fh:
        snapshot = json.load(fh)
    ranked = rank_games(snapshot)
    if case_id is None:
        case_id = os.path.splitext(os.path.basename(in_path))[0]
    out_dir = "/output" if os.path.isdir("/output") else "output"
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, case_id + ".out")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump({"ranked": ranked}, fh)
        fh.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
