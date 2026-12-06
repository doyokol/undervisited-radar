#!/usr/bin/env python3
"""Undervisited Radar: rank under-visited Roblox games by breakout potential.

Reads snapshot JSON files describing games and their recent daily visit
series, and outputs a ranked list (at most 10) of the eligible games
(visits < 25,000) most likely to break out (reach 100,000 visits within
30 days of the snapshot).

Each eligible game's breakout probability is estimated with two models
trained on the 12 public practice snapshots -- a logistic model over
standardized features and an outcome regression that predicts log future
visits -- combined by rank. The list length adapts to the snapshot's
platform-wide drift (the sum of the established-set and eligible-set
recent/first daily-visit medians ratios).

Pure Python 3.13 standard library; no third-party imports.
"""

import glob
import json
import math
import os
import sys

ELIGIBLE_MAX_VISITS = 25000
BREAKOUT_VISITS = 100000

# Model constants trained on the 12 public practice snapshots.
MU = [8.06071, 0.052476, 13.89669, 3.651218, 4.700168, 0.144038, 0.123606,
      0.499785, 0.499785, 0.499785, 0.867736, 4.685423, 0.143594, 9.003302,
      90.626094, 0.24772]
SD = [1.314863, 0.029843, 7.747082, 1.48076, 1.531436, 0.781479, 0.204311,
      0.290292, 0.290292, 0.290292, 0.842729, 1.51418, 0.350678, 1.208212,
      293.044431, 0.16896]
W = [-0.109845, 0.133325, -0.064522, -0.945502, 0.114721, 0.795055,
     -0.243658, 0.373283, 0.404253, 0.375941, -0.221704, 0.739718,
     -0.068068, 0.048031, -0.040406, 0.116955, -5.188015]
COEF = [-0.275764, -6.04306, -0.013937, -0.126643, -0.800501, 0.283074,
        -0.628229, 0.329348, 0.438647, 0.245007, 0.048282, 0.464159,
        -0.312329, 1.443333, -0.00016, 0.866863, 0.172288]
RESID_SD = 0.585463


def mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def median(xs):
    """Median of a sequence; 0.0 for an empty sequence."""
    if not xs:
        return 0.0
    s = sorted(xs)
    n = len(s)
    mid = n // 2
    if n % 2:
        return float(s[mid])
    return (s[mid - 1] + s[mid]) / 2.0


def daily_of(game):
    return [float(x) for x in (game.get("daily_visits") or [])]


def visits_of(game):
    v = game.get("visits")
    return v if v is not None else 0


def drift(games):
    """Median of mean(daily[-3:]) / mean(daily[:3]) over games whose
    mean(daily[:3]) > 20; 1.0 when no game qualifies."""
    ratios = []
    for g in games:
        daily = daily_of(g)
        if not daily:
            continue
        head = mean(daily[:3])
        if head > 20:
            ratios.append(mean(daily[-3:]) / head)
    if not ratios:
        return 1.0
    return median(ratios)


def percentile_ranks(values):
    """Percentile of each value within the set: stable-sort ascending,
    pct = position / (n - 1) if n > 1 else 0.5."""
    n = len(values)
    if n <= 1:
        return [0.5] * n
    order = sorted(range(n), key=lambda i: values[i])
    pct = [0.0] * n
    for pos, idx in enumerate(order):
        pct[idx] = pos / (n - 1)
    return pct


def raw_features(game):
    """Per-game quantities that do not depend on the rest of the set."""
    a = daily_of(game)
    v = visits_of(game)
    favorites = game.get("favorites")
    favorites = favorites if favorites is not None else 0
    sess_raw = game.get("avg_session_min")
    sess = float(sess_raw) if sess_raw is not None else 0.0
    days_raw = game.get("days_since_release")
    days = days_raw if days_raw is not None else 0

    nz = [x for x in a if x != 0]
    med3nz = median([x for x in a[-3:] if x != 0])
    med5nz = median([x for x in a[-5:] if x != 0])
    base = mean(nz[:3]) if nz else 0.0
    trend = med3nz / max(base, 1.0)

    if len(a) >= 2:
        ys = [math.log1p(x) for x in a]
        n = len(a)
        i_mean = (n - 1) / 2.0
        y_mean = mean(ys)
        num = sum((i - i_mean) * (ys[i] - y_mean) for i in range(n))
        den = sum((i - i_mean) ** 2 for i in range(n))
        slope = num / den if den else 0.0
    else:
        slope = 0.0

    if a:
        med_all_but_last = median(a[:-1])
        spike = a[-1] / max(med_all_but_last, 1.0)
    else:
        spike = 0.0

    return {
        "id": game.get("id", ""),
        "v": v,
        "fr": favorites / max(v, 1),
        "sess": sess,
        "days": days,
        "med3nz": med3nz,
        "med5nz": med5nz,
        "trend": trend,
        "slope": slope,
        "spike": spike,
    }


def sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def rank_snapshot(snapshot):
    games = snapshot.get("games") or []
    eligible = []
    established = []
    for g in games:
        if visits_of(g) < ELIGIBLE_MAX_VISITS:
            eligible.append(g)
        else:
            established.append(g)

    di = drift(established) + drift(eligible)
    if di < 1.75 or not eligible:
        return []
    if di < 2.0:
        cap = 3
    elif di < 2.65:
        cap = 6
    else:
        cap = 10

    feats = [raw_features(g) for g in eligible]
    fr_pct = percentile_ranks([f["fr"] for f in feats])
    sess_pct = percentile_ranks([f["sess"] for f in feats])
    med3nz_pct = percentile_ranks([f["med3nz"] for f in feats])

    p1s = []
    p2s = []
    for i, f in enumerate(feats):
        v = f["v"]
        fr = f["fr"]
        sess = f["sess"]
        days = f["days"]
        med3nz = f["med3nz"]
        log_med3nz = math.log1p(med3nz)
        X = [
            math.log1p(v),
            fr,
            sess,
            math.log1p(days),
            log_med3nz,
            math.log(max(f["trend"], 0.05)),
            f["slope"],
            fr_pct[i],
            sess_pct[i],
            med3nz_pct[i],
            fr * sess,
            math.log1p(f["med5nz"]),
            1.0 if days <= 5 else 0.0,
            math.log1p(v + 30 * med3nz),
            f["spike"],
            fr * log_med3nz,
        ]
        z = sum(((X[j] - MU[j]) / SD[j]) * W[j] for j in range(16)) + W[16]
        p1s.append(sigmoid(z))
        lo = sum(X[j] * COEF[j] for j in range(16)) + COEF[16]
        zz = (lo - math.log(BREAKOUT_VISITS)) / RESID_SD
        p2s.append(0.5 * (1.0 + math.erf(zz / math.sqrt(2.0))))

    p1_pct = percentile_ranks(p1s)
    p2_pct = percentile_ranks(p2s)
    combined = [p1_pct[i] + p2_pct[i] for i in range(len(feats))]

    order = sorted(
        range(len(feats)),
        key=lambda i: (-combined[i], str(feats[i]["id"])),
    )
    return [feats[i]["id"] for i in order[:cap]]


def process_snapshot(data):
    return {"ranked": rank_snapshot(data)}


def run_file(in_path, out_path):
    with open(in_path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    result = process_snapshot(data)
    parent = os.path.dirname(os.path.abspath(out_path))
    os.makedirs(parent, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(result, fh)


def run_dir(in_dir, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    for path in sorted(glob.glob(os.path.join(in_dir, "*.in"))):
        base = os.path.splitext(os.path.basename(path))[0]
        run_file(path, os.path.join(out_dir, base + ".out"))


def main(argv):
    if len(argv) >= 3:
        src, dst = argv[1], argv[2]
        if os.path.isdir(src):
            run_dir(src, dst)
        else:
            run_file(src, dst)
        return 0
    if os.path.isdir("/input"):
        run_dir("/input", "/output")
        return 0
    data = json.load(sys.stdin)
    json.dump(process_snapshot(data), sys.stdout)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
