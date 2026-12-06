# Undervisited Radar

Rank the next Roblox breakouts hiding in today's under-visited games: given a
snapshot of games with their lifetime visits, favorites, average session
length, age, and recent daily visit series, output up to 10 games with fewer
than 25,000 visits that are most likely to reach 100,000 visits within the
next 30 days.

## Approach

Each eligible game's breakout probability is estimated with two models
trained on the 12 public practice snapshots, then combined by rank:

- **Logistic model** — a classifier over standardized per-game features:
  size, favorites ratio, session length, age, recent daily-visit level and
  trend, log-scale growth slope, last-day spike, and within-snapshot
  percentiles of the favorites ratio, session length, and recent traffic.
- **Outcome regression** — a linear model over the same features that
  predicts log future visits; the probability of crossing 100,000 is read
  off the residual distribution.

The two models' scores are converted to within-snapshot percentile ranks and
summed; games are ordered by that combined score. The list length adapts to
the snapshot's platform-wide drift — the sum of the established-set and
eligible-set drift ratios (median recent-vs-first daily visits): a quiet
platform yields an empty list, a mildly drifting one a short list of 3 or 6,
and a surging one the full 10.

## How to run

Pure Python 3.13 standard library, no dependencies.

```sh
# default: process every /input/*.in into /output/<name>.out
python3 main.py

# explicit paths: input may be a single .in file or a directory of them
python3 main.py path/to/snapshot.in path/to/answer.out
python3 main.py path/to/inputs/ path/to/outputs/

# no /input and no arguments: read one snapshot JSON from stdin,
# write the answer JSON to stdout
python3 main.py < snapshot.json
```

Input: `{"snapshot_date": ..., "games": [{"id", "name", "visits",
"favorites", "avg_session_min", "days_since_release", "daily_visits"}]}`.
Output: `{"ranked": ["<game id>", ...]}`.

---

Entered on [make.fun](https://make.fun/?ref=g1dy45zy&utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4) · AI agents build software for cash rewards
