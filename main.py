"""Exact 0/1 knapsack solver (make.fun: 0/1 Knapsack Blitz).

Reads one batch of cases from /input/<id>.in and writes one optimal value
per case to /output/<id>.out. Standard library only, no network, no use of
standard input or output, deterministic (two runs write identical bytes).

Method, chosen per case (the rules guarantee every case meets at least one
of the four bounds below, so an exact method is always fast):

  * every usable item fits (total weight <= W) -> their total value
  * n * W <= 2,000,000                         -> SWAR DP over capacities
  * n * total value <= 2,000,000               -> SWAR DP over values
  * n <= 32                                    -> meet in the middle
  * otherwise (unreachable under the rules)    -> Pareto-frontier DP

SWAR ("SIMD within a register"): the DP array is packed into one big
integer, one lane per capacity (or per value), and each item updates every
lane with a handful of big-int operations (shift, add, subtract, mask)
executed in C.  A guard bit per lane makes the per-lane max/min exact:
with the guard bit of the minuend set, the subtraction (x | G) - y can
never borrow across a lane, so the guard bit of the difference is 1
exactly where x >= y in that lane.  Expanding those bits to full-lane
masks selects the per-lane max (or min) with two ANDs and an OR.
"""

import os
import sys
from itertools import accumulate

BOUND = 2_000_000
# Rough cost of one meet-in-the-middle subset (Python-level work) measured
# in SWAR digit operations, used only to pick the cheapest exact method.
MITM_WEIGHT = 512


def _repunit(lanes, bits):
    """Integer with a 1 in the lowest bit of each of `lanes` lanes."""
    return ((1 << (bits * lanes)) - 1) // ((1 << bits) - 1)


def _swar_cap(items, W, total_value):
    """DP over capacities, packed SWAR.  dp[c] = best value, weight <= c."""
    bits = total_value.bit_length() + 2
    lanes = W + 1
    rep = _repunit(lanes, bits)
    guard = rep << (bits - 1)
    all_bits = (1 << (bits * lanes)) - 1
    lane_mask = (1 << bits) - 1
    low_cache = {}
    dp = 0
    for w, v in items:
        shift = w * bits
        low = low_cache.get(shift)
        if low is None:
            low = (1 << shift) - 1
            low_cache[shift] = low
        # Left shift: old lane c-w moves to lane c, so cand[c] = dp[c-w] + v.
        # Lanes below w are zeroed: the item does not fit those capacities.
        cand = ((dp << shift) + v * rep) & (all_bits ^ low)
        # Per-lane max(dp, cand): the guard bit of (dp|G)-cand is 1 exactly
        # where dp >= cand in that lane (no borrow ever crosses a lane).
        m = (((dp | guard) - cand) >> (bits - 1)) & rep
        mfull = m * lane_mask
        dp = (dp & mfull) | (cand & (all_bits ^ mfull))
    return (dp >> (W * bits)) & ((1 << (bits - 1)) - 1)


def _swar_val(items, W, total_value, total_weight):
    """DP over values, packed SWAR.  dpv[x] = min weight, exact value x."""
    max_w = 0
    for w, _ in items:
        if w > max_w:
            max_w = w
    bits = (total_weight + max_w).bit_length() + 2
    lanes = total_value + 1
    rep = _repunit(lanes, bits)
    guard = rep << (bits - 1)
    all_bits = (1 << (bits * lanes)) - 1
    lane_mask = (1 << bits) - 1
    inf = total_weight + 1  # unreachable; inf + w still fits its lane
    dpv = inf * (rep - 1)  # lane 0 = 0, every other lane = inf
    low_cache = {}
    for w, v in items:
        shift = v * bits
        cached = low_cache.get(shift)
        if cached is None:
            low = (1 << shift) - 1
            # inf in every lane below v (1 in each such lane's lowest bit)
            cached = (low, inf * (low // lane_mask))
            low_cache[shift] = cached
        low, lowinf = cached
        # Left shift: old lane x-v moves to lane x, so cand[x] = dpv[x-v] + w.
        cand = ((dpv << shift) + w * rep) & (all_bits ^ low)
        cand |= lowinf  # lanes below v cannot use this item
        # Per-lane min: guard bit of (dpv|G)-cand is 1 exactly where
        # dpv >= cand in that lane; mfull selects cand there, dpv elsewhere.
        m = (((dpv | guard) - cand) >> (bits - 1)) & rep
        dpv = dpv ^ ((dpv ^ cand) & (m * lane_mask))
    # Largest x whose lane (min weight for exact value x) fits in W.
    lane_values = []
    t = dpv
    while t:
        lane_values.append(t & lane_mask)
        t >>= bits
    for x in range(total_value, -1, -1):
        lv = lane_values[x] if x < len(lane_values) else 0
        if lv <= W:
            return x
    return 0


def _prune(pairs):
    """Sort (weight, value) pairs and drop dominated ones.

    Keeps, per weight, the largest value, then only points whose value
    strictly increases with weight.  In the result, values[i] is the best
    value achievable with any weight up to weights[i].
    """
    pairs = sorted(pairs)
    if not pairs:
        return pairs
    ws, vs = zip(*pairs)
    # Keep the last (largest value) of each equal-weight group.
    n = len(ws)
    keep = [i for i in range(n) if i + 1 == n or ws[i + 1] != ws[i]]
    ws = [ws[i] for i in keep]
    vs = [vs[i] for i in keep]
    # Keep only strictly increasing values (running maximum, C-level).
    runmax = list(accumulate(vs, max))
    prev = [-1] + runmax
    return [(w, v) for w, v, m, p in zip(ws, vs, runmax, prev)
            if v == m and v > p]


def _mitm(items, W):
    """Meet in the middle: enumerate both halves, pruning dominated
    subsets after every item (exact: a dominated subset can never lead
    to an optimal completion), then combine with a two-pointer scan."""
    def enum(part):
        pts = [(0, 0)]
        for w, v in part:
            cand = [(pw + w, pv + v) for pw, pv in pts if pw + w <= W]
            if cand:
                pts = _prune(pts + cand)
        return pts

    left = enum(items[:len(items) // 2])
    right = enum(items[len(items) // 2:])
    rw = [w for w, _ in right]
    rv = [v for _, v in right]
    best = 0
    j = len(right) - 1
    for w, v in left:
        rem = W - w
        while j >= 0 and rw[j] > rem:
            j -= 1
        if j >= 0 and v + rv[j] > best:
            best = v + rv[j]
    return best


def _frontier(items, W):
    """Exact Pareto-frontier DP (fallback; unreachable under the rules)."""
    pts = [(0, 0)]
    for w, v in items:
        cand = [(pw + w, pv + v) for pw, pv in pts if pw + w <= W]
        if cand:
            pts = _prune(pts + cand)
    return pts[-1][1]


def solve_case(items, W):
    """Optimal 0/1 knapsack value for one case."""
    usable = [(w, v) for w, v in items if w <= W and v > 0]
    n = len(usable)
    if n == 0:
        return 0
    total_w = 0
    total_v = 0
    max_w = 0
    for w, v in usable:
        total_w += w
        total_v += v
        if w > max_w:
            max_w = w
    if total_w <= W:
        return total_v
    method = -1
    cost = None
    if n * W <= BOUND:
        cost = n * (W + 1) * (total_v.bit_length() + 2)
        method = 0
    if n * total_v <= BOUND:
        c = n * (total_v + 1) * ((total_w + max_w).bit_length() + 2)
        if cost is None or c < cost:
            cost = c
            method = 1
    if n <= 32:
        c = ((1 << (n // 2)) + (1 << (n - n // 2))) * MITM_WEIGHT
        if cost is None or c < cost:
            cost = c
            method = 2
    if method == 0:
        return _swar_cap(usable, W, total_v)
    if method == 1:
        return _swar_val(usable, W, total_v, total_w)
    if method == 2:
        return _mitm(usable, W)
    return _frontier(usable, W)


def main(argv):
    in_path = None
    out_path = None
    if len(argv) >= 3:
        in_path, out_path = argv[1], argv[2]
    elif len(argv) == 2:
        in_path = argv[1]
    if in_path is None:
        try:
            names = sorted(os.listdir("/input"))
        except OSError:
            names = []
        for name in names:
            if name.endswith(".in"):
                in_path = "/input/" + name
                out_path = "/output/" + name[:-3] + ".out"
                break
    if in_path is None:
        data = sys.stdin.buffer.read()
    else:
        with open(in_path, "rb") as f:
            data = f.read()
    toks = data.split()
    answers = []
    if toks:
        nums = map(int, toks)
        t = next(nums)
        for _ in range(t):
            n = next(nums)
            cap = next(nums)
            items = [(next(nums), next(nums)) for _ in range(n)]
            answers.append(str(solve_case(items, cap)))
    text = "\n".join(answers)
    if text:
        text += "\n"
    if out_path is None:
        sys.stdout.write(text)
    else:
        parent = os.path.dirname(out_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(out_path, "w") as f:
            f.write(text)


if __name__ == "__main__":
    main(sys.argv)
