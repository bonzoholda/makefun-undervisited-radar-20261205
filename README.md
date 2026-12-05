# Undervisited Radar: Rank the Next Roblox Breakout

[![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun)
[![Rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/bonzoholda/makefun-undervisited-radar-20261205/rank.svg)](https://make.fun)
[![Reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/bonzoholda/makefun-undervisited-radar-20261205/reward.svg)](https://make.fun)

A program that reads one snapshot of Roblox game records and writes a
ranked list of at most 10 eligible games (under 25,000 visits) it
expects to pass 100,000 visits within the 30 days after the snapshot.

## How it picks

`main.py` (standard library only, Python 3.13) predicts, for every
eligible game, the log of the visits it will gain over the next 30 days,
with a small linear model fitted by ordinary least squares on the kit's
12 public practice snapshots, whose 30-day outcomes are known (R² 0.81,
residual sd 0.76). Features are standardised within each snapshot:

- **Recent level** — mean daily visits over the last 3 days, and total
  visits so far.
- **Sustained growth** — log-linear slope of daily visits, eased toward
  1 when the history is short, so a 3-day launch ramp is not mistaken
  for steady growth; plus the last-7 vs first-7 ratio and the last-3 vs
  last-7 acceleration.
- **Steadiness** — spread of the day-to-day log changes. Spiky and
  fading games score badly; steady growers score well.
- **Staying power** — share of visits that became favorites, and average
  session length (noisy but positive).
- **Age and history** — younger games grow faster; the count of days
  with any visits at all.

Games are ranked by P(breakout): the chance that visits plus the next
30 days reach 100,000, under lognormal residuals. How many to name
follows the week kind, read off the platform drift (whole-snapshot
daily totals, last 3 days vs first 3): a dead week (drift under 1.09
with a near-flat slope) gets an empty list, since any pick scores 0
there and an empty list scores 1; quiet weeks get up to 3 picks,
normal weeks up to 6, viral weeks up to 10. The caps are deliberately
tight: in a quiet week only 2–4 games break out, and every extra pick
dilutes the score, so picking fewer, better games beats picking ten.

## Local results (dev examples, my own scoring)

| case | score | bar 0.4 |
| --- | --- | --- |
| ex1 | 1.00 | pass |
| p01–p03 (quiet) | 0.47 / 0.30 / 0.77 | 2 of 3 |
| p04–p06 (normal) | 0.45 / 0.36 / 0.28 | 1 of 3 |
| p07–p09 (viral) | 0.70 / 0.77 / 0.46 | 3 of 3 |
| p10–p12 (dead) | 1.00 / 1.00 / 1.00 | 3 of 3 |

Dev total **76/100**. Runs in ~0.1s per case (cap 2s), deterministic:
two runs write identical bytes.

## Run it

```bash
python3 main.py /path/to/<id>.in /path/to/<id>.out
# or: reads /input/<id>.in, writes /output/<id>.out
```

## License

MIT — see `LICENSE`.
