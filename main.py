#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

For one snapshot, list the eligible games (under 25,000 visits) most
likely to reach 100,000 visits within the 30 days after the snapshot.

How it decides: a small linear model predicts, for each eligible game,
the log of the visits it will gain over the next 30 days. The model was
fitted by ordinary least squares on the kit's 12 public practice
snapshots (R^2 0.81, residual sd 0.76), with every feature standardised
inside the snapshot it is scored in. A game's score is the chance its
predicted gain carries it to 100,000 visits, under lognormal residuals.
How many games to name follows the week the snapshot comes from, read
off the platform's own drift: a dead week names none (an empty list is
the only answer that scores there), a quiet week names up to 3, a
normal week up to 6, a viral week up to 10.

Standard library only, no network, no randomness: the same input always
writes the same bytes. Reads /input/<id>.in, writes /output/<id>.out.
"""

import glob
import json
import math
import os
import statistics
import sys

# Fitted by least squares on the 12 public practice snapshots (the fit
# script lives beside this repository, not in it): the target is
# log(30-day gain + 1), features standardised within each snapshot.
OFFSET = 8.009469726074833
WEIGHTS = {
    "level3": 1.150209436179443,
    "level_total": 0.223378075236694,
    "ratio7": -0.243553808519599,
    "accel3": -0.150260373040202,
    "slope": 0.652813643485134,
    "fav_share": 0.064822453532577,
    "session": 0.070883370995727,
    "age_log": -0.360895761007408,
    "active_days": -0.022176657482035,
    "wobble": -0.489604501901615,
}
SPREAD = 0.759207906935337

ELIGIBLE_UNDER = 25000
BREAKOUT_AT = 100000
MOST_PICKS = 10


def window_mean(daily, count, from_start=False):
    """Mean of the first or the last `count` daily counts."""
    if not daily:
        return 0.0
    part = daily[:count] if from_start else daily[-count:]
    return sum(part) / len(part)


def growth_multiplier(daily):
    """Per-day multiplier from a log-linear fit over the days with
    visits, eased toward 1 when the history is short: a launch ramp
    over three days is not the same as steady growth."""
    pts = [(i, math.log(v)) for i, v in enumerate(daily) if v > 0]
    if len(pts) < 3:
        return 1.0
    n = len(pts)
    mx = sum(p[0] for p in pts) / n
    my = sum(p[1] for p in pts) / n
    den = sum((p[0] - mx) ** 2 for p in pts) or 1.0
    slope = sum((p[0] - mx) * (p[1] - my) for p in pts) / den
    raw = math.exp(slope)
    nz = len(pts)
    return 1.0 + (raw - 1.0) * (min(nz, 14) / 14.0)


def jitter(daily):
    """How jumpy the day-to-day log changes are (0 on short histories):
    spiky and fading games score badly, steady growers score well."""
    logs = [math.log(v) for v in daily if v > 0]
    if len(logs) < 3:
        return 0.0
    diffs = [logs[i + 1] - logs[i] for i in range(len(logs) - 1)]
    return statistics.pstdev(diffs) if len(diffs) > 1 else 0.0


def summarize(game):
    """The ten features for one game, in the order WEIGHTS lists them."""
    daily = game["daily_visits"]
    visits = game["visits"]
    last3 = window_mean(daily, 3)
    last7 = window_mean(daily, 7)
    first7 = window_mean(daily, 7, from_start=True)
    return {
        "level3": math.log(last3 + 1.0),
        "level_total": math.log(visits + 1.0),
        "ratio7": last7 / first7 if first7 > 0 else 0.0,
        "accel3": last3 / last7 if last7 > 0 else 0.0,
        "slope": growth_multiplier(daily),
        "fav_share": game["favorites"] / visits if visits > 0 else 0.0,
        "session": game["avg_session_min"],
        "age_log": math.log(game["days_since_release"]),
        "active_days": float(sum(1 for v in daily if v > 0)),
        "wobble": jitter(daily),
    }


def week_mood(games):
    """(drift, relative daily slope) of the whole snapshot's totals:
    the platform's own direction, which says what kind of week this is."""
    if not games:
        return 0.0, 0.0
    nd = len(games[0]["daily_visits"])
    totals = [sum(g["daily_visits"][i] for g in games) for i in range(nd)]
    first3 = sum(totals[:3]) / 3.0
    last3 = sum(totals[-3:]) / 3.0
    drift = last3 / first3 if first3 > 0 else 0.0
    xs = list(range(nd))
    xm = sum(xs) / nd
    ym = sum(totals) / nd
    den = sum((x - xm) ** 2 for x in xs) or 1.0
    slope = sum((x - xm) * (y - ym) for x, y in zip(xs, totals)) / den
    return drift, (slope / ym if ym > 0 else 0.0)


def pick_limit(drift, rel_slope):
    """How many games to name for this kind of week (None = none at
    all): extra picks dilute the score, so quiet weeks stay short."""
    if drift < 1.09 and rel_slope < 0.010:
        return 0  # dead week: only the empty list scores
    if drift < 1.285:
        return 3
    if drift < 1.465:
        return 6
    return MOST_PICKS


def gauss_cdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def choose(snapshot):
    """The ranked list of game ids for one snapshot (at most 10).
    Ties on the breakout chance break toward the smaller id, so the
    order is fully determined and two runs write identical bytes."""
    games = snapshot["games"]
    eligible = [g for g in games if g["visits"] < ELIGIBLE_UNDER]
    if not eligible:
        return []
    keys = list(WEIGHTS.keys())
    feats = [summarize(g) for g in eligible]
    centre = {k: sum(f[k] for f in feats) / len(feats) for k in keys}
    scale = {}
    for k in keys:
        var = sum((f[k] - centre[k]) ** 2 for f in feats) / len(feats)
        scale[k] = math.sqrt(var) or 1.0
    drift, rel_slope = week_mood(games)
    limit = pick_limit(drift, rel_slope)
    if limit == 0:
        return []
    scored = []
    for game, f in zip(eligible, feats):
        pred = OFFSET + sum(
            WEIGHTS[k] * (f[k] - centre[k]) / scale[k] for k in keys)
        need = BREAKOUT_AT - game["visits"]
        if need <= 0:
            prob = 1.0
        else:
            prob = gauss_cdf((pred - math.log(need + 1.0)) / SPREAD)
        scored.append((prob, game["id"]))
    scored.sort(key=lambda r: (-r[0], r[1]))
    return [gid for _, gid in scored[:limit]]


def pick_input(argv):
    """The snapshot path: argv, then the input dir, then /input."""
    if len(argv) > 1:
        return argv[1]
    for d in (os.environ.get("MAKEFUN_INPUT_DIR"), "/input"):
        if d and os.path.isdir(d):
            found = sorted(glob.glob(os.path.join(d, "*.in")))
            if found:
                return found[0]
    raise SystemExit("no input snapshot found (pass its path as argv[1])")


def pick_output(argv, in_path):
    """The answer path, named after the input case."""
    case_id = os.path.splitext(os.path.basename(in_path))[0]
    if len(argv) > 2:
        return argv[2]
    for d in (os.environ.get("MAKEFUN_OUTPUT_DIR"), "/output"):
        if d and os.path.isdir(d):
            return os.path.join(d, case_id + ".out")
    return case_id + ".out"


def run(argv):
    in_path = pick_input(argv)
    out_path = pick_output(argv, in_path)
    with open(in_path, "r", encoding="utf-8") as fh:
        snapshot = json.load(fh)
    picks = choose(snapshot)
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": picks}, separators=(",", ":")) + "\n")
    print("wrote", out_path, "picks:", len(picks))
    return 0


if __name__ == "__main__":
    sys.exit(run(sys.argv))
