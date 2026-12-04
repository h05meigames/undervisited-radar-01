# Undervisited Radar: Rank the Next Roblox Breakout

[![Bounty](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/h05meigames/undervisited-radar-01/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/h05meigames/undervisited-radar-01/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Entry for [Undervisited Radar: Rank the Next Roblox Breakout](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4) on make.fun.

Referral: https://make.fun/r/0ene8b3q

## What it does

`main.ts` (Node 22, stdlib only, deterministic) reads one Roblox snapshot
from `MAKEFUN_INPUT_DIR` (default `/input`) and writes a ranked shortlist of
game ids to `MAKEFUN_OUTPUT_DIR/<id>.out` (default `/output`): the eligible
games (under 25,000 total visits) most likely to pass 100,000 visits within
the next 30 days, likeliest first, at most 10.

## How it ranks

1. **Week kind from the whole platform.** The median per-game daily-growth
   slope and median week-2/week-1 visit ratio separate the four simulated
   week kinds: no-breakout weeks drift down, quiet weeks are flat, normal
   weeks rise a little, viral weeks rise a lot. A no-breakout week answers
   with an empty list (any pick there scores 0; empty scores 1). List length
   follows the kind: none 0, quiet 2, normal 5, viral 10 — with only 2–4
   breakouts in a quiet week, extra picks dilute the score.
2. **Logistic breakout probability.** Twelve features per game (daily-growth
   slope of log visits, log-linear fit quality, recent level, week-2/week-1
   growth, spike ratio, favorites share, session length, age, total visits,
   biggest single-day jump, days of history, last-day level) feed a logistic
   regression fitted offline on the kit's 12 public practice snapshots
   (2,325 eligible games, 68 breakouts). The weights are hard-coded in
   `main.ts`; nothing is trained or fetched at run time.
3. **Projection gate.** A pick must still project to ≥ 100,000 total visits
   under an exponential projection of its recent daily level at its
   (fit-discounted, spike-penalised) growth rate — this removes flat games
   the probability model likes for their level alone.

## Local results (kit checker, bar 0.4)

- v1 (exponential projection only): 10/13 public examples passed, score sum 8.19.
- v2 (logistic model + projection gate): **12/13 passed, score sum 9.05** —
  the same 12/13 leave-one-case-out, so the gain is not memorisation. The
  one miss (p06) holds two breakouts no snapshot can show: a 1-day-old game
  with a single nonzero day, and a game flat for 14 days that only starts
  rising after the snapshot.

Synthetic checks: steady growers rank above a one-day-spike game (the spike
is not picked); a quiet week of steady growers returns them ranked; a
flat/declining week returns an empty list; two runs are byte-identical; empty
or malformed input still yields a valid empty answer without crashing.

```sh
mkdir -p in out
cp <snapshot>.in in/
MAKEFUN_INPUT_DIR=in MAKEFUN_OUTPUT_DIR=out node main.ts
cat out/<id>.out
```
