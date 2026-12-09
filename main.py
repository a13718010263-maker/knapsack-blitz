#!/usr/bin/env python3
"""Fast exact 0/1 knapsack solver (make.fun Knapsack Blitz).

Reads the batch from /input/<id>.in (the only file in /input) and writes
one answer per case to /output/<id>.out. Standard input is closed and
standard output is not read, so this program uses files only.

Method, per case (n = usable items, those with weight <= W and value > 0):
  * nothing usable -> 0
  * total usable weight <= W -> the sum of the values (they all fit)
  * otherwise the cheapest exact method the case's bounds allow:
      - DP over capacities when n * W is small,
      - DP over values when n * total value is small,
      - meet in the middle when n <= 30,
      - a Pareto-frontier DP as a fallback (the rules guarantee one of
        the bounds above, so this should never be needed).
Before dispatch, items are reduced per weight: among items of the same
weight w only the floor(W / w) most valuable can ever be used (any
optimal solution uses at most that many of weight w, and they must be
the most valuable ones), which cuts the 20,000-item / W=60 cases from
20,000 items to about 250. All arithmetic is exact Python integers.
"""

import bisect
import os

INF = 10 ** 30


def dp_capacity(items, W):
    """Max value with capacity W; items is a list of (weight, value)."""
    dp = [0] * (W + 1)
    for w, v in items:
        # dp[c] = max(dp[c], dp[c - w] + v), using the pre-item dp:
        # the right-hand side is fully built before the slice is assigned.
        dp[w:] = [a if a >= b + v else b + v for a, b in zip(dp[w:], dp)]
    return dp[W]


def dp_value(items, total_v, W):
    """Max value with capacity W, via min weight per value."""
    dp = [INF] * (total_v + 1)
    dp[0] = 0
    for w, v in items:
        dp[v:] = [a if a <= b + w else b + w for a, b in zip(dp[v:], dp)]
    ans = total_v
    while dp[ans] > W:
        ans -= 1
    return ans


def meet_in_the_middle(items, W):
    """Exact solver for n <= 30: split, enumerate, prune, bisect."""
    half = len(items) // 2
    left = items[:half]
    right = items[half:]
    subs = [(0, 0)]
    for w, v in left:
        subs += [(a + w, b + v) for a, b in subs if a + w <= W]
    other = [(0, 0)]
    for w, v in right:
        other += [(a + w, b + v) for a, b in other if a + w <= W]
    other.sort()
    weights = []
    values = []
    best = -1
    for w, v in other:
        if v > best:
            best = v
            weights.append(w)
            values.append(v)
    ans = 0
    for w, v in subs:
        i = bisect.bisect_right(weights, W - w) - 1
        if i >= 0:
            tot = v + values[i]
            if tot > ans:
                ans = tot
    return ans


def pareto_dp(items, W):
    """Exact fallback: keep the non-dominated (weight, value) frontier."""
    frontier = [(0, 0)]
    for w, v in items:
        merged = sorted(frontier + [(fw + w, fv + v) for fw, fv in frontier
                                     if fw + w <= W])
        pruned = []
        best = -1
        for fw, fv in merged:
            if fv > best:
                best = fv
                pruned.append((fw, fv))
        frontier = pruned
    return frontier[-1][1] if frontier else 0


def reduce_by_weight(items, W):
    """Keep, per weight w, only the floor(W / w) most valuable items."""
    items.sort(key=lambda p: (p[0], -p[1]))
    out = []
    i = 0
    n = len(items)
    while i < n:
        w = items[i][0]
        j = i + 1
        while j < n and items[j][0] == w:
            j += 1
        take = W // w
        if take > j - i:
            take = j - i
        out.extend(items[i:i + take])
        i = j
    return out


def solve_case(items, W):
    """items: usable (weight, value) pairs. Returns the exact max value."""
    n = len(items)
    if n == 0 or W == 0:
        return 0
    total_w = 0
    total_v = 0
    for w, v in items:
        total_w += w
        total_v += v
    if total_w <= W:
        return total_v
    items = reduce_by_weight(items, W)
    n = len(items)
    cap_cost = n * W
    val_cost = n * total_v
    if n <= 30 and min(cap_cost, val_cost) > 300000:
        return meet_in_the_middle(items, W)
    if cap_cost <= val_cost and cap_cost <= 2000000:
        return dp_capacity(items, W)
    if val_cost <= 2000000:
        return dp_value(items, total_v, W)
    if n <= 30:
        return meet_in_the_middle(items, W)
    return pareto_dp(items, W)


def solve_all(nums):
    """nums: all integers of the input. Returns the list of answers."""
    if not nums:
        return []
    p = 0
    t = nums[0]
    p = 1
    answers = []
    for _ in range(t):
        n = nums[p]
        W = nums[p + 1]
        p += 2
        items = []
        for _ in range(n):
            w = nums[p]
            v = nums[p + 1]
            p += 2
            if w <= W and v > 0:
                items.append((w, v))
        answers.append(solve_case(items, W))
    return answers


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    names = [nm for nm in os.listdir(in_dir) if nm.endswith(".in")]
    if not names:
        # No input file: nothing to solve, exit cleanly instead of crashing.
        return
    name = names[0]
    with open(os.path.join(in_dir, name), "rb") as f:
        data = f.read()
    nums = list(map(int, data.split()))
    answers = solve_all(nums)
    out_name = name[:-3] + ".out" if name.endswith(".in") else name + ".out"
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, out_name), "w") as f:
        f.write("\n".join(str(a) for a in answers))
        if answers:
            f.write("\n")


if __name__ == "__main__":
    main()
