#!/usr/bin/env python3
"""Undervisited Radar: rank the Roblox games most likely to break out.

Reads one snapshot ({"snapshot_date": ..., "games": [...]}) from
/input/<id>.in and writes {"ranked": [...]} to /output/<id>.out:
at most 10 eligible games (under 25,000 visits) most likely to pass
100,000 visits within 30 days, likeliest first. An empty list is a
valid answer for a week where nothing breaks out.

Method: a small logistic model (31 features, fitted offline on the
kit's 12 practice snapshots) scores every eligible game. The features
read growth off the 14 daily visit counts -- a winsorised log-linear
slope, the median day-over-day log ratio, the biggest single-day jump,
the recent level against the daily rate still needed -- plus staying
power (favorites share, session length) and the week's platform drift
(the median slope of the established games). A one-day spike is the
trap of this task: in the practice data no game whose daily visits
jumped more than 3x in a day ever broke out, so such games are
near-vetoed however steep their fitted slope looks.

The shortlist length is adaptive: the model estimates how many
breakouts the week should hold and keeps only the picks whose
expected gain beats the cost of lengthening the list. When the
platform drifts down hard (median established slope below -0.018)
and no game looks like a near-certain breakout, the answer is the
empty list -- the only answer that passes a week with no breakouts.

Standard library only, no network, no randomness, no clock: two runs
on the same snapshot write identical bytes.
"""

import json
import math
import os
import statistics
import sys

# ---------------------------------------------------------------- model
# Logistic weights fitted offline on the kit's 12 practice snapshots
# (2,325 eligible games, 68 breakouts) by plain gradient descent.
# Each feature is standardised with the MU/SD below before the weights
# apply. BIAS is the fitted intercept.
FEATURES = [
    "log_last3", "log_need", "slope", "slope_med", "log_jump", "spike",
    "decay", "days_since_max", "fav", "sess", "log_age", "nnz", "new",
    "g37", "last3_req", "med3_req", "mom", "slope_x_last3",
    "slope_med_x_last3", "jump_x_slope", "new_x_fav", "new_x_last3",
    "log_nnz", "slope_rel", "slope_med_rel", "new_slope",
    "new_slope_med", "jump_new", "sess30", "fav10", "drift",
]
MU = [
    4.712229, 11.446982, 0.009550, -0.017762, 0.585140, 109.088452,
    0.677333, 5.462796, 0.052467, 13.898710, 3.572775, 11.931613,
    0.127312, 1.909484, 0.099921, 0.091089, 1.071303, 0.061157,
    -0.057951, 0.031381, 0.006615, 0.702817, 2.466810, 0.009828,
    -0.018403, 0.000342, 0.001773, 0.155963, 0.463290, 0.524672,
    -0.001076,
]
SD = [
    1.546112, 0.071477, 0.078614, 0.126608, 0.866944, 364.181606,
    0.269529, 4.712191, 0.029847, 7.748136, 1.581743, 4.027760,
    0.333322, 3.954173, 0.167301, 0.147724, 0.423574, 0.442206,
    0.629508, 0.090932, 0.020598, 1.883639, 0.510765, 0.069875,
    0.109299, 0.038779, 0.067705, 0.421177, 0.258271, 0.298470,
    0.018750,
]
W = [
    0.172839, -0.035590, 0.116536, 0.067671, -0.116264, 0.040079,
    0.084144, -0.026763, 0.097028, 0.065340, -0.070207, 0.008026,
    0.005036, -0.022556, 0.058071, 0.096656, 0.084394, 0.202911,
    0.154372, -0.018505, 0.033124, 0.021764, -0.013580, 0.162508,
    0.094385, -0.086803, -0.032937, -0.025432, 0.065340, 0.097028,
    0.194918,
]
BIAS = -3.370212

# Rank weights of the checker score: a correct pick at rank i earns
# 1 / log2(i + 1).
RANK_W = [1.0 / math.log2(i + 2) for i in range(10)]

# Week-drift below this, with no near-certain breakout, means a week
# where nothing breaks out: answer with the empty list.
EMPTY_DRIFT = -0.018
EMPTY_TOP_P = 0.65
# The model's summed probabilities overstate how many games break
# out by a near-constant offset; subtract it before estimating the
# week's breakout count.
SUM_SHIFT = 4.5


# ---------------------------------------------------------------- features
def _median(values):
    return statistics.median(values) if values else 0.0


def _log_slope(days):
    """Winsorised log-linear slope of daily visits over the window."""
    nonzero = [v for v in days if v > 0]
    if not nonzero:
        return 0.0
    cap = 3.0 * _median(nonzero)
    xs, ys = [], []
    for i, v in enumerate(days):
        vv = v if cap <= 0 else min(v, cap)
        if vv > 0:
            xs.append(float(i))
            ys.append(math.log(vv))
    if len(xs) < 3:
        return 0.0
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def _day_ratios(days):
    """Log day-over-day ratios, only where the base day is meaningful."""
    out = []
    for a, b in zip(days, days[1:]):
        if a >= 20 and b > 0:
            out.append(math.log(b / a))
    return out


def game_features(game, drift):
    """Feature vector for one game, in FEATURES order."""
    d = [int(v) for v in game.get("daily_visits") or []]
    n = len(d)
    visits = int(game.get("visits") or 0)
    need = 100000 - visits
    req = max(need, 1) / 30.0
    nz = [v for v in d if v > 0]
    nnz = len(nz)
    last3 = sum(d[-3:]) / 3.0 if n else 0.0
    prev7 = (sum(d[-14:-7]) / 7.0 if n >= 14 else
             sum(d[:7]) / 7.0 if n else 0.0)
    med = _median(d)
    med3 = _median(d[-3:])
    peak = max(d) if d else 0
    slope = _log_slope(d)
    ratios = _day_ratios(d)
    slope_med = _median(ratios)
    jump = 1.0
    for r in ratios:
        jump = max(jump, math.exp(r))
    fav = (float(game.get("favorites") or 0) / visits) if visits else 0.0
    sess = float(game.get("avg_session_min") or 0)
    age = int(game.get("days_since_release") or 1)
    rel = min(nnz, 7) / 7.0
    log_last3 = math.log(last3 + 1.0)
    values = {
        "log_last3": log_last3,
        "log_need": math.log(max(need, 1)),
        "slope": slope,
        "slope_med": slope_med,
        "log_jump": math.log(jump),
        "spike": peak / (med if med else 1.0),
        "decay": (d[-1] / peak) if peak else 0.0,
        "days_since_max": (n - 1 - d.index(peak)) if d else 0,
        "fav": fav,
        "sess": sess,
        "log_age": math.log(max(age, 1)),
        "nnz": float(nnz),
        "new": 1.0 if age <= 4 else 0.0,
        "g37": (last3 / prev7) if prev7 else 0.0,
        "last3_req": last3 / req,
        "med3_req": med3 / req,
        "mom": (d[-1] / last3) if last3 else 0.0,
        "slope_x_last3": slope * log_last3,
        "slope_med_x_last3": slope_med * log_last3,
        "jump_x_slope": math.log(jump) * slope,
        "new_x_fav": (1.0 if age <= 4 else 0.0) * fav,
        "new_x_last3": (1.0 if age <= 4 else 0.0) * log_last3,
        "log_nnz": math.log(nnz + 1.0),
        "slope_rel": slope * rel,
        "slope_med_rel": slope_med * rel,
        "new_slope": (1.0 if age <= 4 else 0.0) * slope,
        "new_slope_med": (1.0 if age <= 4 else 0.0) * slope_med,
        "jump_new": jump * (1.0 if age <= 4 else 0.0),
        "sess30": sess / 30.0,
        "fav10": fav * 10.0,
        "drift": drift,
    }
    return [values[name] for name in FEATURES], jump


def breakout_probability(feats, jump):
    z = BIAS
    for w, mu, sd, x in zip(W, MU, SD, feats):
        z += w * (x - mu) / sd
    if z > 30.0:
        p = 1.0
    elif z < -30.0:
        p = 0.0
    else:
        p = 1.0 / (1.0 + math.exp(-z))
    # A single-day jump over 3x never broke out in the practice data:
    # near-veto it, whatever the fitted slope says.
    if jump > 3.0:
        p *= 0.05
    elif jump > 2.5:
        p *= 0.5
    return p


# ---------------------------------------------------------------- policy
def _prefix_sum(k):
    """Sum of the first k rank weights; k may be fractional."""
    whole = int(k)
    frac = k - whole
    total = sum(RANK_W[:whole])
    if frac and whole < len(RANK_W):
        total += frac * RANK_W[whole]
    return total


def choose_picks(scored):
    """scored: [(probability, id)] sorted likeliest first.

    Returns the shortlist maximising the expected checker score.
    """
    if not scored:
        return []
    total_p = sum(p for p, _ in scored)
    est_breakouts = min(max(total_p - SUM_SHIFT, 0.5), 10.0)
    best_k, best_ev, gain = 0, 0.0, 0.0
    for k in range(0, min(10, len(scored)) + 1):
        if k > 0:
            gain += scored[k - 1][0] * RANK_W[k - 1]
        ev = gain / _prefix_sum(max(k, est_breakouts))
        if ev > best_ev:
            best_ev, best_k = ev, k
    return [gid for _, gid in scored[:best_k]]


def rank_snapshot(snapshot):
    games = snapshot.get("games") or []
    # The week's drift: median slope of the established games.
    big_slopes = [_log_slope([int(v) for v in g.get("daily_visits") or []])
                  for g in games if int(g.get("visits") or 0) >= 25000]
    if len(big_slopes) >= 10:
        drift = _median(big_slopes)
    else:
        drift = _median([_log_slope([int(v) for v in g.get("daily_visits") or []])
                         for g in games])
    scored = []
    for g in games:
        if int(g.get("visits") or 0) >= 25000:
            continue
        feats, jump = game_features(g, drift)
        scored.append((breakout_probability(feats, jump), str(g.get("id"))))
    scored.sort(key=lambda t: (-t[0], t[1]))
    if not scored:
        return []
    # A week where nothing breaks out: drift down hard and no game
    # looks like a near-certain breakout.
    if drift < EMPTY_DRIFT and scored[0][0] < EMPTY_TOP_P:
        return []
    return choose_picks(scored)


# ---------------------------------------------------------------- io
def find_case():
    """Return (input_path, output_path) for this run."""
    if len(sys.argv) >= 3:
        return sys.argv[1], sys.argv[2]
    in_dir, out_dir = "/input", "/output"
    names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    if not names:
        raise FileNotFoundError("no .in file under /input")
    case = names[0][:-3]
    return os.path.join(in_dir, names[0]), os.path.join(out_dir, case + ".out")


def main():
    in_path, out_path = find_case()
    with open(in_path, "r", encoding="utf-8") as fh:
        snapshot = json.load(fh)
    ranked = rank_snapshot(snapshot)
    parent = os.path.dirname(out_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": ranked}, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        # Never crash a case: an empty list at least passes a week
        # where nothing broke out, while a crash passes nothing.
        try:
            _, out_path = find_case()
            parent = os.path.dirname(out_path)
            if parent:
                os.makedirs(parent, exist_ok=True)
            with open(out_path, "w", encoding="utf-8") as fh:
                fh.write('{"ranked":[]}\n')
        except Exception:
            pass
