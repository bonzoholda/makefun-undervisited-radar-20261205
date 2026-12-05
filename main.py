#!/usr/bin/env python3
"""Rank the next Roblox breakout (Undervisited Radar).

Reads one snapshot ({"snapshot_date": ..., "games": [...]}) from
/input/<id>.in and writes a ranked list of at most 10 eligible game ids
to /output/<id>.out as {"ranked": [...]}.

Method, fitted on the 12 public practice snapshots the kit ships
(outcomes known: each game's visits 30 days after its snapshot):

- For every eligible game (visits < 25,000) predict log(visits in the
  next 30 days + 1) with a small linear model on features standardised
  within the snapshot. The model was fit by ordinary least squares on
  the practice snapshots (R^2 0.81, residual sd 0.79).
- The features that matter: recent daily level (mean of the last 3
  days), sustained growth (log-linear slope of daily visits, shrunk
  toward 1 when the history is short, so a 3-day launch ramp is not
  mistaken for steady growth), steadiness (standard deviation of
  day-to-day log changes -- spiky and fading games score badly),
  favorites share and session length (staying power, noisy but
  positive), and age (younger games grow faster). A high last-7-days
  vs first-7-days ratio predicts *lower* future growth once steady
  growth is accounted for: games that already surged tend to fade.
- Rank by P(breakout): the chance the game's visits plus its next
  30 days reach 100,000, under lognormal residuals.
- Pick count follows the week kind, read off the platform drift
  (whole-snapshot daily totals, last 3 days vs first 3): a dead week
  (drift under 1.09 with a near-flat slope) gets an empty list, since
  any pick scores 0 there and an empty list scores 1; quiet weeks get
  up to 3 picks, normal weeks up to 6, viral weeks up to 10. The caps
  are deliberately tight: in a quiet week only 2-4 games break out,
  and every extra pick dilutes the score, so picking fewer, better
  games beats picking ten.

Standard library only, no network, no randomness: two runs write
identical bytes. Runs in milliseconds on a 340-game snapshot.
"""

import glob
import json
import math
import os
import statistics
import sys

# Linear model for log(30-day visits + 1), fit by OLS on the 12 public
# practice snapshots (features standardised within each snapshot).
INTERCEPT = 8.106601290200153
COEF = {
    "log_last3": 1.1866682500199357,
    "log_visits": 0.2081983311409503,
    "growth7": -0.2360100656167295,
    "accel": -0.1699017626956929,
    "logg": 0.720083132633701,
    "fav": 0.06392887236988856,
    "ses": 0.08645800954276431,
    "age": -0.3462152319092542,
    "nz": -0.0748048886210321,
    "logdiff_std": -0.5358360457141291,
}
KEYS = list(COEF.keys())
RESID_SD = 0.7874034368012907

ELIGIBLE_VISITS = 25000
BREAKOUT_VISITS = 100000
MAX_PICKS = 10


def log_growth(daily):
    """Per-day multiplier from a log-linear fit on positive days,
    shrunk toward 1 when few days have any visits."""
    pts = [(i, math.log(v)) for i, v in enumerate(daily) if v > 0]
    if len(pts) < 3:
        return 1.0
    n = len(pts)
    xm = sum(p[0] for p in pts) / n
    ym = sum(p[1] for p in pts) / n
    den = sum((p[0] - xm) ** 2 for p in pts) or 1.0
    slope = sum((p[0] - xm) * (p[1] - ym) for p in pts) / den
    raw = math.exp(slope)
    nz = len(pts)
    return 1.0 + (raw - 1.0) * (min(nz, 14) / 14.0)


def logdiff_std(daily):
    """Volatility of day-to-day log changes (0 for short histories)."""
    pts = [math.log(v) for v in daily if v > 0]
    if len(pts) < 3:
        return 0.0
    diffs = [pts[i + 1] - pts[i] for i in range(len(pts) - 1)]
    return statistics.pstdev(diffs) if len(diffs) > 1 else 0.0


def features(game):
    daily = game["daily_visits"]
    n = len(daily)
    last3 = sum(daily[-3:]) / 3.0
    tail7 = daily[-7:] if n >= 7 else daily
    head7 = daily[:7] if n >= 7 else daily
    last7 = sum(tail7) / len(tail7)
    first7 = sum(head7) / len(head7)
    visits = game["visits"]
    return {
        "log_last3": math.log(last3 + 1.0),
        "log_visits": math.log(visits + 1.0),
        "growth7": last7 / first7 if first7 > 0 else 0.0,
        "accel": last3 / last7 if last7 > 0 else 0.0,
        "logg": log_growth(daily),
        "fav": game["favorites"] / visits if visits > 0 else 0.0,
        "ses": game["avg_session_min"],
        "age": math.log(game["days_since_release"]),
        "nz": float(sum(1 for v in daily if v > 0)),
        "logdiff_std": logdiff_std(daily),
    }


def platform_drift(games):
    """(last-3-days / first-3-days ratio, relative daily slope) of the
    whole snapshot's daily visits."""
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


def norm_cdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def rank_games(snapshot):
    games = snapshot["games"]
    eligible = [g for g in games if g["visits"] < ELIGIBLE_VISITS]
    if not eligible:
        return []
    feats = [features(g) for g in eligible]
    mu = {k: sum(f[k] for f in feats) / len(feats) for k in KEYS}
    sd = {}
    for k in KEYS:
        var = sum((f[k] - mu[k]) ** 2 for f in feats) / len(feats)
        sd[k] = math.sqrt(var) or 1.0
    drift, pslope = platform_drift(games)
    if drift < 1.09 and pslope < 0.010:
        return []  # dead week: an empty list is the only passing answer
    if drift < 1.285:
        cap = 3
    elif drift < 1.465:
        cap = 6
    else:
        cap = MAX_PICKS
    scored = []
    for game, f in zip(eligible, feats):
        pred_log = INTERCEPT + sum(
            COEF[k] * (f[k] - mu[k]) / sd[k] for k in KEYS)
        need = BREAKOUT_VISITS - game["visits"]
        if need <= 0:
            prob = 1.0
        else:
            prob = norm_cdf((pred_log - math.log(need + 1.0)) / RESID_SD)
        scored.append((prob, game["id"]))
    scored.sort(key=lambda r: (-r[0], r[1]))
    return [gid for _, gid in scored[:cap]]


def find_input(argv):
    if len(argv) > 1:
        return argv[1]
    for d in (os.environ.get("MAKEFUN_INPUT_DIR"), "/input"):
        if d and os.path.isdir(d):
            found = sorted(glob.glob(os.path.join(d, "*.in")))
            if found:
                return found[0]
    raise SystemExit("no input snapshot found (pass its path as argv[1])")


def find_output(argv, in_path):
    case_id = os.path.splitext(os.path.basename(in_path))[0]
    if len(argv) > 2:
        return argv[2]
    for d in (os.environ.get("MAKEFUN_OUTPUT_DIR"), "/output"):
        if d and os.path.isdir(d):
            return os.path.join(d, case_id + ".out")
    return case_id + ".out"


def main(argv):
    in_path = find_input(argv)
    out_path = find_output(argv, in_path)
    with open(in_path, "r", encoding="utf-8") as fh:
        snapshot = json.load(fh)
    picks = rank_games(snapshot)
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": picks}, separators=(",", ":")) + "\n")
    print("wrote", out_path, "picks:", len(picks))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
