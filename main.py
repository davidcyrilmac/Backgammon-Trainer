"""backgammon_all.py -- the whole Backgammon Best Move project in ONE file.

Run it from PyCharm (right-click > Run, or add a mode word under
Run > Edit Configurations > Parameters) or from a terminal:

    python backgammon_all.py analyze 3 1      # console: best plays, no Kivy
    python backgammon_all.py app              # touch app (pip install kivy)
    python backgammon_all.py arena --games 400
    python backgammon_all.py train            # pip install numpy
    python backgammon_all.py test

Put net.json (the trained network) in the same folder. Without it the engine
falls back to the hand-built heuristic evaluator.

Sections: engine (rules, exact shot odds, search) | network (pure-Python
neural evaluator) | arena | trainer | tests | Kivy app | command line.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")      # one BLAS thread per process
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import json
import math
import multiprocessing as mp
import random
import sys
import tempfile
import threading
import time
from operator import mul

try:
    import numpy as np          # only needed for training and its tests
except ImportError:
    np = None

HERE = os.path.dirname(os.path.abspath(__file__))
NETFILE = os.path.join(HERE, "net.json")


# ==========================================================================
# 1. ENGINE: rules, move generation, shot odds, search
# ==========================================================================
ENGINE_DOC = """Pure-Python backgammon move engine (no dependencies).

Conventions
-----------
The side to move is always "me" and is written with POSITIVE numbers.

    board[i]   i = 0..23  ->  point number i+1 from my side.
               I move from high index to low index; bearing off happens
               "below" index 0 (my home board is indices 0..5).
               Positive = my checkers, negative = opponent's checkers.
    bar_me, bar_opp, off_me, off_opp : checkers on the bar / borne off.

The opponent is handled by flipping the whole position (flipped()), so the
same move generator and evaluator serve both sides.

What is exact and what is an estimate
-------------------------------------
* Legal-move generation (forced-move rules, bar entry, bearing off): exact.
* Shot odds ("x/36 rolls hit a blot"): exact enumeration of the 21 dice
  outcomes, including combination shots and blocked intermediate points.
* Win % / equity: an ESTIMATE from a hand-built evaluator (pip count, race
  formula, points, primes, anchors, blot exposure) searched 1 or 2 plies.
  It is not a neural network, so very close decisions may differ from
  GNU Backgammon or XG.
"""

# (die1, die2, weight out of 36)
ROLLS = [(a, b, 1 if a == b else 2) for a in range(1, 7) for b in range(a, 7)]


# --------------------------------------------------------------------------
# Position
# --------------------------------------------------------------------------
class Position:
    __slots__ = ("board", "bar_me", "bar_opp", "off_me", "off_opp")

    def __init__(self, board=None, bar_me=0, bar_opp=0, off_me=0, off_opp=0):
        self.board = list(board) if board is not None else [0] * 24
        self.bar_me = bar_me
        self.bar_opp = bar_opp
        self.off_me = off_me
        self.off_opp = off_opp

    def copy(self):
        return Position(self.board, self.bar_me, self.bar_opp,
                        self.off_me, self.off_opp)

    def flipped(self):
        """Same position seen from the other side of the board."""
        return Position([-x for x in reversed(self.board)],
                        self.bar_opp, self.bar_me, self.off_opp, self.off_me)

    def key(self):
        return (tuple(self.board), self.bar_me, self.bar_opp,
                self.off_me, self.off_opp)


def opening_position():
    p = Position()
    p.board[23] = 2
    p.board[12] = 5
    p.board[7] = 3
    p.board[5] = 5
    p.board[0] = -2
    p.board[11] = -5
    p.board[16] = -3
    p.board[18] = -5
    return p


def validate(pos):
    """Return a list of human-readable problems (empty list = looks fine)."""
    problems = []
    me = sum(x for x in pos.board if x > 0) + pos.bar_me + pos.off_me
    opp = -sum(x for x in pos.board if x < 0) + pos.bar_opp + pos.off_opp
    if me != 15:
        problems.append("Light has %d checkers (should be 15)" % me)
    if opp != 15:
        problems.append("Red has %d checkers (should be 15)" % opp)
    return problems


def pip_counts(pos):
    """(my pips, opponent pips)."""
    b = pos.board
    me = 25 * pos.bar_me
    opp = 25 * pos.bar_opp
    for i in range(24):
        v = b[i]
        if v > 0:
            me += (i + 1) * v
        elif v < 0:
            opp += (24 - i) * (-v)
    return me, opp


# --------------------------------------------------------------------------
# Move generation
# --------------------------------------------------------------------------
def _all_home(pos):
    if pos.bar_me:
        return False
    b = pos.board
    for i in range(6, 24):
        if b[i] > 0:
            return False
    return True


def _single_moves(pos, die):
    """Legal single-die moves as (src, dst). src 24 = bar, dst -1 = off."""
    b = pos.board
    out = []
    if pos.bar_me:
        dst = 24 - die
        if b[dst] >= -1:
            out.append((24, dst))
        return out
    home = _all_home(pos)
    hi = -1
    for i in range(23, -1, -1):
        if b[i] > 0:
            hi = i
            break
    for src in range(hi, -1, -1):
        if b[src] <= 0:
            continue
        dst = src - die
        if dst >= 0:
            if b[dst] >= -1:
                out.append((src, dst))
        elif home and (dst == -1 or src == hi):
            out.append((src, -1))
    return out


def _apply(pos, mv):
    src, dst = mv
    n = pos.copy()
    nb = n.board
    hit = False
    if src == 24:
        n.bar_me -= 1
    else:
        nb[src] -= 1
    if dst == -1:
        n.off_me += 1
    else:
        if nb[dst] == -1:
            nb[dst] = 1
            n.bar_opp += 1
            hit = True
        else:
            nb[dst] += 1
    return n, hit


def _pt(p):
    if p == 24:
        return "bar"
    if p == -1:
        return "off"
    return str(p + 1)


def _notation(steps):
    chains = []  # each: [points, hit flags]
    for src, dst, hit in steps:
        for ch in chains:
            if ch[0][-1] == src and src != -1:
                ch[0].append(dst)
                ch[1].append(hit)
                break
        else:
            chains.append([[src, dst], [False, hit]])
    parts = []
    for pts, hits in chains:
        s = _pt(pts[0])
        for k in range(1, len(pts)):
            last = (k == len(pts) - 1)
            if last or hits[k]:
                s += "/" + _pt(pts[k]) + ("*" if hits[k] else "")
        parts.append((-pts[0], s))
    count = {}
    order = []
    for _, s in sorted(parts):
        if s in count:
            count[s] += 1
        else:
            count[s] = 1
            order.append(s)
    return " ".join(s if count[s] == 1 else "%s(%d)" % (s, count[s])
                    for s in order)


class Play:
    __slots__ = ("steps", "pos", "notation")

    def __init__(self, steps, pos):
        self.steps = steps
        self.pos = pos
        self.notation = _notation(steps)


def generate_plays(pos, d1, d2):
    """All distinct legal plays (resulting positions) for the roll d1-d2.

    Implements the forced-move rules: use as many dice as possible, and if
    only one die can be played, it must be the larger one when possible.
    """
    if d1 == d2:
        orders = [[d1] * 4]
    else:
        orders = [[d1, d2], [d2, d1]]
    runs = []
    best = 0
    for order in orders:
        level = {pos.key(): (pos, [])}
        depth = 0
        for die in order:
            nxt = {}
            for p, steps in level.values():
                for mv in _single_moves(p, die):
                    np_, hit = _apply(p, mv)
                    k = np_.key()
                    if k not in nxt:
                        nxt[k] = (np_, steps + [(mv[0], mv[1], hit)])
            if not nxt:
                break
            level = nxt
            depth += 1
        runs.append((depth, level, order))
        best = max(best, depth)
    if best == 0:
        return []
    runs = [r for r in runs if r[0] == best]
    if best == 1 and d1 != d2:
        big = max(d1, d2)
        if any(r[2][0] == big for r in runs):
            runs = [r for r in runs if r[2][0] == big]
    merged = {}
    for _, level, _ in runs:
        for k, (p, steps) in level.items():
            if k not in merged:
                merged[k] = Play(steps, p)
    return list(merged.values())


# --------------------------------------------------------------------------
# Exact shot odds
# --------------------------------------------------------------------------
def _open(b, idx):
    return b[idx] >= -1


def _clear(b, s, t, x):
    """Every intermediate landing spot from s down to t (step x) is open."""
    p = s - x
    while p > t:
        if b[p] <= -2:
            return False
        p -= x
    return True


def _best_hit(b, bar, blots, srcs, a, c):
    """Largest pip loss the roller can inflict with roll a-c (0 = no hit).

    b is the board from the ROLLER's side (positive = roller). blots are
    indices of the other side's single checkers; loss = index + 1 pips.
    """
    best = 0
    if a == c:
        x = a
        if bar:
            if b[24 - x] <= -2:
                return 0
            kbar, koth = 5 - bar, 4 - bar
        else:
            kbar, koth = 0, 4
        for t in blots:
            loss = t + 1
            if loss <= best:
                continue
            if kbar > 0:
                d = 24 - t
                if d % x == 0 and d // x <= kbar and _clear(b, 24, t, x):
                    best = loss
                    continue
            if koth > 0:
                for s in srcs:
                    d = s - t
                    if (d > 0 and d % x == 0 and d // x <= koth
                            and _clear(b, s, t, x)):
                        best = loss
                        break
        return best

    if bar >= 2:
        for t in blots:
            loss = t + 1
            if loss > best and (t == 24 - a or t == 24 - c):
                best = loss
        return best
    if bar == 1:
        for e, r in ((a, c), (c, a)):
            ent = 24 - e
            if not _open(b, ent):
                continue
            starts = srcs + [ent]
            for t in blots:
                loss = t + 1
                if loss <= best:
                    continue
                if t == ent:
                    best = loss
                    continue
                for s in starts:
                    if s - t == r:
                        best = loss
                        break
        return best

    for t in blots:
        loss = t + 1
        if loss <= best:
            continue
        for s in srcs:
            d = s - t
            if d <= 0:
                continue
            if d == a or d == c:
                best = loss
                break
            if d == a + c and (_open(b, s - a) or _open(b, s - c)):
                best = loss
                break
    return best


def hit_stats(pos):
    """The opponent is on roll and shoots at my blots.

    Returns (rolls_that_hit out of 36, expected pips lost, number of blots).
    """
    f = pos.flipped()
    b = f.board
    bar = f.bar_me  # opponent checkers on the bar
    blots = [t for t in range(24) if b[t] == -1]
    if not blots:
        return 0, 0.0, 0
    srcs = [s for s in range(24) if b[s] > 0]
    nhit = 0
    loss_sum = 0
    for a, c, w in ROLLS:
        best = _best_hit(b, bar, blots, srcs, a, c)
        if best:
            nhit += w
            loss_sum += w * best
    return nhit, loss_sum / 36.0, len(blots)


# --------------------------------------------------------------------------
# Evaluation (estimate)
# --------------------------------------------------------------------------
HOME_PT = [0.5, 1.5, 2.0, 3.0, 4.0, 3.0]          # made point, idx 0..5
OUTER_PT = {6: 2.5, 7: 2.0, 8: 1.0, 9: 0.5}       # bar, 8, 9, 10 points
ANCHOR = {18: 3.0, 19: 5.0, 20: 4.0, 21: 2.5, 22: 1.0, 23: 0.5}
PRIME = [0, 0, 0, 2.0, 5.0, 9.0, 14.0]


def _phi(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _has_contact(pos):
    b = pos.board
    max_me = -1
    if pos.bar_me:
        max_me = 24
    else:
        for i in range(23, -1, -1):
            if b[i] > 0:
                max_me = i
                break
    min_opp = 99
    if pos.bar_opp:
        min_opp = -1
    else:
        for i in range(24):
            if b[i] < 0:
                min_opp = i
                break
    return max_me > min_opp


def _race_waste(pos):
    """Keith-style wastage adjustment, bear-off phase only."""
    if not _all_home(pos):
        return 0
    m = [max(0, x) for x in pos.board[:6]]
    w = 2 * max(0, m[0] - 1) + max(0, m[1] - 1) + max(0, m[2] - 2)
    for i in (3, 4, 5):
        if m[i] == 0:
            w += 1
    return w


def _structure(pos):
    b = pos.board
    s = 0.0
    run = best = 0
    for i in range(12):
        if b[i] >= 2:
            if i < 6:
                s += HOME_PT[i]
            else:
                s += OUTER_PT.get(i, 0.0)
            run += 1
            best = max(best, run)
        else:
            run = 0
    s += PRIME[min(best, 6)]
    for i in range(18, 24):
        if b[i] >= 2:
            s += ANCHOR[i]
    for i in range(24):
        if b[i] > 3:
            s -= 0.8 * (b[i] - 3)
    s -= 4.0 * pos.bar_me
    return s


def heuristic_evaluate(pos, me_on_roll):
    """Estimated cubeless equity for me in [-1, 1] (about 2*P(win) - 1)."""
    if pos.off_me >= 15:
        return 1.0
    if pos.off_opp >= 15:
        return -1.0
    me_p, opp_p = pip_counts(pos)
    if not _has_contact(pos):
        a_me = me_p + _race_waste(pos)
        a_op = opp_p + _race_waste(pos.flipped())
        d = a_op - a_me + (4.0 if me_on_roll else -4.0)
        sigma = 2.13 * math.sqrt(max(10.0, (a_me + a_op) / 2.0))
        return 2.0 * _phi(d / sigma) - 1.0

    f = pos.flipped()
    score = (opp_p - me_p) + (4.0 if me_on_roll else -4.0)
    score += _structure(pos) - _structure(f)
    _, l_me, _ = hit_stats(pos)   # opponent shooting at my blots
    _, l_op, _ = hit_stats(f)     # me shooting at his blots
    b = pos.board
    my_board = sum(1 for i in range(6) if b[i] >= 2)
    opp_board = sum(1 for i in range(18, 24) if b[i] <= -2)
    f_me = 1.2 + 0.12 * opp_board   # being hit hurts more vs a strong board
    f_op = 1.2 + 0.12 * my_board
    if me_on_roll:
        score += f_op * l_op - 0.25 * f_me * l_me
    else:
        score += -f_me * l_me + 0.25 * f_op * l_op
    return 2.0 * _phi(score / 22.0) - 1.0




# --------------------------------------------------------------------------
# Pluggable evaluator: heuristic by default, neural network when installed
# --------------------------------------------------------------------------
_NET = None


def set_net(net):
    """Install a PyNet (or None to go back to the heuristic)."""
    global _NET
    _NET = net


def using_net():
    return _NET is not None


def evaluate(pos, me_on_roll):
    """Equity for me. Neural network if one is installed, else heuristic."""
    if _NET is not None:
        return _NET.evaluate(pos, me_on_roll)
    return heuristic_evaluate(pos, me_on_roll)


def score_text(c):
    if _NET is not None:
        return "equity %+.3f" % c.equity
    return "win %.1f%%" % c.win_pct


def gap_text(best, c):
    if _NET is not None:
        return "%+.3f" % (c.equity - best.equity)
    return "%.1f%% behind" % (best.win_pct - c.win_pct)

# --------------------------------------------------------------------------
# Search
# --------------------------------------------------------------------------
def dance_rolls(pos):
    """Opponent has checkers on the bar: on how many of the 36 rolls can he
    not enter at all? Light's home point x is blocked when we hold 2+ there
    and a die of x enters on it. None if his bar is empty."""
    if pos.bar_opp <= 0:
        return None
    blocked = [pos.board[x] >= 2 for x in range(6)]
    return sum(w for a, c, w in ROLLS if blocked[a - 1] and blocked[c - 1])


def dance_text(c):
    return "" if c.dance is None else "Red dances %d/36" % c.dance



class Candidate:
    __slots__ = ("notation", "pos", "steps", "equity", "ply",
                 "shot_rolls", "blots", "pips", "dance")

    def __init__(self, play):
        self.notation = play.notation
        self.pos = play.pos
        self.steps = play.steps
        self.equity = 0.0
        self.ply = 1
        self.shot_rolls = 0
        self.blots = 0
        self.pips = 0
        self.dance = None      # rolls on which Red cannot enter (of 36)

    @property
    def win_pct(self):
        return (self.equity + 1.0) * 50.0


def _two_ply(cpos):
    """Average over the opponent's 21 rolls of his best reply (by my eval)."""
    f = cpos.flipped()
    total = 0.0
    for a, c, w in ROLLS:
        plays = generate_plays(f, a, c)
        if not plays:
            v = evaluate(cpos, True)
        else:
            v = 2.0
            for pl in plays:
                e = evaluate(pl.pos.flipped(), True)
                if e < v:
                    v = e
        total += w * v
    return total / 36.0


def analyze(pos, d1, d2, depth=2, top_n=8, progress=None):
    """Rank every legal play for roll d1-d2.

    depth 1: static evaluation after the move (instant).
    depth 2: the best `top_n` plays are re-scored by averaging over all 21
             opponent rolls and his best reply.
    Returns a list of Candidate, best first. Plays scored at 2 ply come
    first (ply == 2); the remainder are ordered by 1-ply score.
    """
    cands = []
    for pl in generate_plays(pos, d1, d2):
        c = Candidate(pl)
        c.equity = evaluate(pl.pos, False)
        c.shot_rolls, _, c.blots = hit_stats(pl.pos)
        c.pips = pip_counts(pl.pos)[0]
        c.dance = dance_rolls(pl.pos)
        cands.append(c)
    cands.sort(key=lambda c: -c.equity)
    if depth >= 2 and cands:
        k = min(top_n, len(cands))
        for i in range(k):
            cands[i].equity = _two_ply(cands[i].pos)
            cands[i].ply = 2
            if progress:
                progress(i + 1, k)
        head = sorted(cands[:k], key=lambda c: -c.equity)
        cands = head + cands[k:]
    return cands


# --------------------------------------------------------------------------
# Rating a manual play against the engine
# --------------------------------------------------------------------------
def rate_play(start, d1, d2, final, top_n=10):
    """How good was the play that turned `start` into `final` for roll d1-d2?

    Every legal play is ranked (the best `top_n` by 1-ply are re-scored at
    2-ply; the player's own play is always scored at 2-ply too, so the
    comparison is like for like). Returns None if `final` is not reachable.
    """
    cands = analyze(start, d1, d2, depth=2, top_n=top_n)
    key = final.key()
    mine = next((c for c in cands if c.pos.key() == key), None)
    if mine is None:
        return None
    if mine.ply != 2:
        mine.equity = _two_ply(mine.pos)
        mine.ply = 2
    scored = sorted((c for c in cands if c.ply == 2), key=lambda c: -c.equity)
    rest = [c for c in cands if c.ply != 2]
    best = scored[0]
    rank = 1 + sum(1 for c in scored if c.equity > mine.equity + 1e-9)
    return {"cands": scored + rest, "mine": mine, "best": best, "rank": rank,
            "n": len(cands), "scored": len(scored),
            "loss": max(0.0, best.equity - mine.equity)}


def verdict(loss, rank):
    """Plain-language grade for an equity loss (points per game)."""
    if rank == 1:
        return "Best move"
    if loss < 0.005:
        return "Essentially equal"
    if loss < 0.03:
        return "Good"
    if loss < 0.06:
        return "Inaccuracy"
    if loss < 0.12:
        return "Mistake"
    return "Blunder"


def rating_text(r):
    """(headline, detail) describing a rate_play() result."""
    mine, best = r["mine"], r["best"]
    play = mine.notation or "no move"
    if r["n"] == 1:
        return ("Forced: %s was your only legal play." % play, "")
    if r["scored"] == r["n"]:
        where = "#%d of %d legal plays" % (r["rank"], r["n"])
    else:
        where = "#%d among the engine's %d best candidates (of %d legal " \
                "plays)" % (r["rank"], r["scored"], r["n"])
    head = "Your play %s: %s." % (play, where)
    if r["rank"] == 1:
        return (head, "Best move: you found the engine's top play.")
    loss = r["loss"]
    amount = ("%.3f equity" % loss) if _NET is not None \
        else ("%.1f%% win chance" % (loss * 50.0))
    detail = "%s: %s behind the best play, %s." % (
        verdict(loss, r["rank"]), amount, best.notation or "no move")
    if loss < 0.02:
        detail += (" A gap this small is within the evaluator's margin "
                   "of error.")
    return (head, detail)


# --------------------------------------------------------------------------
# Board editing helpers used by the touch UI (pure functions, unit-tested)
# --------------------------------------------------------------------------
def count_side(pos, side):
    """Total checkers for side 'L' (me, positive) or 'R' (opponent)."""
    if side == "L":
        return sum(x for x in pos.board if x > 0) + pos.bar_me + pos.off_me
    return -sum(x for x in pos.board if x < 0) + pos.bar_opp + pos.off_opp


def edit_point(pos, idx, side, delta):
    """Add (+1) or remove (-1) one checker of `side` on point index idx.
    Returns True if the position changed."""
    sign = 1 if side == "L" else -1
    v = pos.board[idx]
    if delta > 0:
        if v * sign < 0 or count_side(pos, side) >= 15:
            return False
        pos.board[idx] += sign
        return True
    if v * sign > 0:
        pos.board[idx] -= sign
        return True
    return False


def edit_bar(pos, side, delta):
    if side == "L":
        if delta > 0 and count_side(pos, "L") < 15:
            pos.bar_me += 1
            return True
        if delta < 0 and pos.bar_me > 0:
            pos.bar_me -= 1
            return True
    else:
        if delta > 0 and count_side(pos, "R") < 15:
            pos.bar_opp += 1
            return True
        if delta < 0 and pos.bar_opp > 0:
            pos.bar_opp -= 1
            return True
    return False


def refusal_reason(pos, kind, idx, side, delta):
    """Plain-English reason an edit_point/edit_bar/edit_off call was refused."""
    name = "Light" if side == "L" else "Red"
    other = "Red" if side == "L" else "Light"
    sign = 1 if side == "L" else -1
    if kind == "point" and pos.board[idx] * sign < 0:
        return ("Point %d holds %s checkers but the %s button is selected. "
                "Press %s to edit them, or use Move." % (idx + 1, other, name,
                                                         other))
    if delta > 0:
        if count_side(pos, side) >= 15:
            return ("%s already has 15 checkers on the board. Remove one "
                    "first, or use Move." % name)
        return "Nothing changed."
    where = {"point": "point %d" % (idx + 1 if idx is not None else 0),
             "bar": "the bar", "off": "the off tray"}[kind]
    return "There is no %s checker on %s to remove." % (name, where)


def edit_off(pos, side, delta):
    if side == "L":
        if delta > 0 and count_side(pos, "L") < 15:
            pos.off_me += 1
            return True
        if delta < 0 and pos.off_me > 0:
            pos.off_me -= 1
            return True
    else:
        if delta > 0 and count_side(pos, "R") < 15:
            pos.off_opp += 1
            return True
        if delta < 0 and pos.off_opp > 0:
            pos.off_opp -= 1
            return True
    return False


# --------------------------------------------------------------------------
# Manual play: one turn at a time, legal moves only
# --------------------------------------------------------------------------
def _max_dice(pos, dice, memo):
    """Most of the dice in `dice` (a tuple) that can still be played."""
    if not dice:
        return 0
    key = (pos.key(), tuple(sorted(dice)))
    got = memo.get(key)
    if got is not None:
        return got
    best = 0
    for d in set(dice):
        rest = list(dice)
        rest.remove(d)
        rest = tuple(rest)
        for mv in _single_moves(pos, d):
            n = 1 + _max_dice(_apply(pos, mv)[0], rest, memo)
            if n > best:
                best = n
            if best == len(dice):
                break
        if best == len(dice):
            break
    memo[key] = best
    return best


class Turn:
    """A manual turn for the side to move (Light), enforcing every rule:
    each die is used by exactly one checker move, entering from the bar comes
    first, blocked points and illegal bear-offs are refused, as many dice as
    possible must be played, and if only one die can be played it must be the
    larger one when both are playable on their own.
    """

    def __init__(self, pos, d1, d2):
        self.start = pos.copy()
        self.pos = pos.copy()
        self.dice = (d1, d2)
        self.remaining = [d1] * 4 if d1 == d2 else [d1, d2]
        self.memo = {}
        self.total = _max_dice(self.pos, tuple(self.remaining), self.memo)
        self.history = []        # (pos_before, src, dst, die, hit)

    @property
    def used(self):
        return len(self.history)

    def finished(self):
        return self.used >= self.total

    def legal_moves(self):
        """Every legal next checker move as (src, dst, die).
        src 24 = bar, dst -1 = bear off."""
        out = []
        if self.finished():
            return out
        for d in sorted(set(self.remaining)):
            rest = list(self.remaining)
            rest.remove(d)
            rest = tuple(rest)
            for mv in _single_moves(self.pos, d):
                p2, _ = _apply(self.pos, mv)
                if (self.used + 1 + _max_dice(p2, rest, self.memo)
                        == self.total):
                    out.append((mv[0], mv[1], d))
        if (self.total == 1 and self.used == 0
                and len(set(self.remaining)) == 2):
            big = max(self.remaining)
            if any(m[2] == big for m in out):
                out = [m for m in out if m[2] == big]
        return out

    def play(self, src, dst, die):
        if (src, dst, die) not in self.legal_moves():
            raise ValueError("illegal move")
        pos2, hit = _apply(self.pos, (src, dst))
        self.history.append((self.pos, src, dst, die, hit))
        self.remaining.remove(die)
        self.pos = pos2
        return hit

    def undo(self):
        if not self.history:
            return False
        pos, src, dst, die, hit = self.history.pop()
        self.pos = pos
        self.remaining.append(die)
        return True

    def notation(self):
        return _notation([(s, d, h) for (_, s, d, _, h) in self.history])


# ==========================================================================
# 2. NEURAL NETWORK EVALUATOR (pure Python)
# ==========================================================================
NET_DOC = """Neural-network position evaluator (pure Python, no NumPy).

This module is what the phone app uses. Training lives in section 4 (NumPy).

Viewpoint convention
--------------------
The network always sees the position from the side that is ON ROLL
(that side's checkers are positive, exactly like bgengine.Position).
It outputs five probabilities for the side on roll:

    o0 = P(win)
    o1 = P(win a gammon or better)
    o2 = P(win a backgammon)
    o3 = P(lose a gammon or worse)
    o4 = P(lose a backgammon)

Cubeless equity (points per game) = (2*o0 - 1) + (o1 - o3) + (o2 - o4)

Inputs: 198 numbers (a TD-Gammon-style encoding). Almost all are zero, so the
forward pass only touches the non-zero ones ("sparse"), which keeps pure
Python fast enough for the 2-ply search on a phone.
"""

N_IN = 198
N_OUT = 5


# --------------------------------------------------------------------------
# Feature encoding
# --------------------------------------------------------------------------
def encode(pos):
    """Sparse features of `pos` for the side on roll -> (indices, values).

    0..95    my checkers, 4 units per point:  >=1, >=2, >=3, (n-3)/2
    96..191  opponent checkers, same layout
    192/193  my bar / opp bar  (n/2)
    194/195  my off / opp off  (n/15)
    196      contact still exists (1.0)
    197      pip-count lead (opp - me)/50, clipped to +-3
    """
    idx = []
    val = []
    b = pos.board
    me_pips = 25 * pos.bar_me
    opp_pips = 25 * pos.bar_opp
    max_me = 24 if pos.bar_me else -1
    min_opp = -1 if pos.bar_opp else 99
    for i in range(24):
        v = b[i]
        if v == 0:
            continue
        if v > 0:
            base = i * 4
            n = v
            me_pips += (i + 1) * n
            if i > max_me:
                max_me = i
        else:
            base = 96 + i * 4
            n = -v
            opp_pips += (24 - i) * n
            if i < min_opp:
                min_opp = i
        idx.append(base)
        val.append(1.0)
        if n >= 2:
            idx.append(base + 1)
            val.append(1.0)
            if n >= 3:
                idx.append(base + 2)
                val.append(1.0)
                if n > 3:
                    idx.append(base + 3)
                    val.append((n - 3) / 2.0)
    if pos.bar_me:
        idx.append(192)
        val.append(pos.bar_me / 2.0)
    if pos.bar_opp:
        idx.append(193)
        val.append(pos.bar_opp / 2.0)
    if pos.off_me:
        idx.append(194)
        val.append(pos.off_me / 15.0)
    if pos.off_opp:
        idx.append(195)
        val.append(pos.off_opp / 15.0)
    if max_me > min_opp:
        idx.append(196)
        val.append(1.0)
    d = (opp_pips - me_pips) / 50.0
    if d:
        idx.append(197)
        val.append(max(-3.0, min(3.0, d)))
    return idx, val


# --------------------------------------------------------------------------
# Probabilities, equity, terminal positions
# --------------------------------------------------------------------------
def equity(o):
    """Cubeless equity for the side on roll from the 5 probabilities."""
    return (2.0 * o[0] - 1.0) + (o[1] - o[3]) + (o[2] - o[4])


def flip_probs(o):
    """The same position described by the OTHER side (self-inverse)."""
    return [1.0 - o[0], o[3], o[4], o[1], o[2]]


def terminal_points(pos):
    """Points won (1, 2 or 3) by 'me' (positive side) in a finished game."""
    if pos.off_opp > 0:
        return 1.0
    if pos.bar_opp or any(pos.board[i] < 0 for i in range(6)):
        return 3.0
    return 2.0


# --------------------------------------------------------------------------
# Pure-Python network
# --------------------------------------------------------------------------
class PyNet:
    def __init__(self, W1, b1, W2, b2, meta=None):
        self.W1 = W1                      # N_IN lists of H floats
        self.b1 = b1                      # H floats
        self.W2T = [list(col) for col in zip(*W2)]   # N_OUT lists of H floats
        self.b2 = b2                      # N_OUT floats
        self.hidden = len(b1)
        self.meta = meta or {}

    def probs(self, pos):
        idx, val = encode(pos)
        h = self.b1
        W1 = self.W1
        for i, v in zip(idx, val):
            row = W1[i]
            if v == 1.0:
                h = [a + r for a, r in zip(h, row)]
            else:
                h = [a + v * r for a, r in zip(h, row)]
        h = [math.tanh(x) for x in h]
        out = []
        for b, w in zip(self.b2, self.W2T):
            z = b + sum(map(mul, h, w))
            z = -30.0 if z < -30.0 else (30.0 if z > 30.0 else z)
            out.append(1.0 / (1.0 + math.exp(-z)))
        return out

    def evaluate(self, pos, me_on_roll):
        """Same contract as bgengine.heuristic_evaluate: equity for 'me'."""
        if pos.off_me >= 15:
            return terminal_points(pos)
        if pos.off_opp >= 15:
            return -terminal_points(pos.flipped())
        if me_on_roll:
            return equity(self.probs(pos))
        return -equity(self.probs(pos.flipped()))


def load(path):
    """Load a net exported by the trainer (net.json)."""
    with open(path) as f:
        d = json.load(f)
    if len(d["W1"]) != N_IN:
        raise ValueError("net.json has %d inputs, expected %d"
                         % (len(d["W1"]), N_IN))
    return PyNet(d["W1"], d["b1"], d["W2"], d["b2"], d.get("meta"))


# ==========================================================================
# 3. ARENA: evaluator vs evaluator
# ==========================================================================
ARENA_DOC = """Arena: play two evaluators against each other and report who is better.

Examples (PyCharm: Run > Edit Configurations > Parameters, or a terminal):
    python backgammon_all.py arena --a net.json --b random    --games 100
    python backgammon_all.py arena --a net.json --b heuristic --games 200

A "player" is one of:  random | heuristic | <path to net.json>
Both sides pick the move that maximises their own evaluator's score one ply
ahead (no search), so this compares the evaluators fairly and quickly.
Scores are in points per game (single win = 1, gammon = 2, backgammon = 3).
"""

class RandomPlayer:
    name = "random"

    def __init__(self, rng):
        self.rng = rng

    def choose(self, plays):
        return self.rng.randrange(len(plays))


class EvalPlayer:
    def __init__(self, name, fn):
        self.name = name
        self.fn = fn          # fn(pos_after_my_move) -> equity for me

    def choose(self, plays):
        best_i, best_v = 0, -1e9
        for i, pl in enumerate(plays):
            v = self.fn(pl.pos)
            if v > best_v:
                best_i, best_v = i, v
        return best_i


def make_player(spec, rng):
    if spec == "random":
        return RandomPlayer(rng)
    if spec == "heuristic":
        return EvalPlayer("heuristic",
                          lambda p: heuristic_evaluate(p, False))
    net = load(spec)
    return EvalPlayer(spec, lambda p: net.evaluate(p, False))


def play_game(players, rng, max_plies=1000):
    """players[0] moves first. Returns (winner_index, points) or None."""
    pos = opening_position()
    turn = 0
    for _ in range(max_plies):
        d1, d2 = rng.randint(1, 6), rng.randint(1, 6)
        plays = generate_plays(pos, d1, d2)
        if plays:
            pos = plays[players[turn].choose(plays)].pos
            if pos.off_me >= 15:
                return turn, terminal_points(pos)
        pos = pos.flipped()
        turn ^= 1
    return None


def match(spec_a, spec_b, games, seed=1, verbose=False):
    """Returns dict with A's results. Colours/first move alternate."""
    rng = random.Random(seed)
    a = make_player(spec_a, rng)
    b = make_player(spec_b, rng)
    pts, wins, played = [], 0, 0
    for g in range(games):
        order = [a, b] if g % 2 == 0 else [b, a]
        res = play_game(order, rng)
        if res is None:
            continue
        winner, points = res
        a_won = order[winner] is a
        pts.append(points if a_won else -points)
        wins += a_won
        played += 1
        if verbose and (g + 1) % 20 == 0:
            print("  %d/%d games, A wins %.1f%%" %
                  (g + 1, games, 100.0 * wins / played))
    n = len(pts)
    mean = sum(pts) / n
    var = sum((x - mean) ** 2 for x in pts) / max(1, n - 1)
    return {"games": n, "win_pct": 100.0 * wins / n, "ppg": mean,
            "se": math.sqrt(var / n)}


def arena_main():
    ap = argparse.ArgumentParser(description=ARENA_DOC,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--a", default=NETFILE)
    ap.add_argument("--b", default="heuristic")
    ap.add_argument("--games", type=int, default=100)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    t0 = time.time()
    r = match(args.a, args.b, args.games, args.seed, verbose=True)
    print("\nA = %s   vs   B = %s" % (args.a, args.b))
    print("A wins %.1f%% of %d games; A averages %+.3f points/game "
          "(+/- %.3f standard error)   [%.0fs]" %
          (r["win_pct"], r["games"], r["ppg"], r["se"], time.time() - t0))
    if abs(r["ppg"]) < 2 * r["se"]:
        print("Difference is within noise: play more games to separate them.")


# ==========================================================================
# 4. TRAINER: TD(lambda) self-play (needs NumPy)
# ==========================================================================
TRAIN_DOC = """Trainer: teach a neural network backgammon by self-play (TD-Gammon style).

Run in PyCharm (Run > Edit Configurations > Parameters) or a terminal:

    python backgammon_all.py train                       # sensible defaults, runs until Ctrl+C
    python backgammon_all.py train --iters 200 --workers 4
    python backgammon_all.py train --resume net.npz      # continue where you stopped

It writes two files next to the script after every iteration:
    net.npz   full training state (weights + optimiser) -> use with --resume
    net.json  weights only -> drop it next to backgammon_all.py for the app, or pass
              it to the arena

How it learns
-------------
The network plays both sides of many games against itself, always choosing the
move its own evaluation likes best one ply ahead. When a game ends, every
position in it receives a training target built from the real outcome and the
network's own later opinions (a TD(lambda) "lambda-return"). Positions that
led to wins are pushed toward "good", and so on. No human knowledge is used.

Needs only NumPy:   pip install numpy
"""

os.environ.setdefault("OMP_NUM_THREADS", "1")      # one BLAS thread per process




MAX_PLIES = 600


# --------------------------------------------------------------------------
# NumPy network + Adam
# --------------------------------------------------------------------------
class Net:
    def __init__(self, hidden=64, seed=0):
        rng = np.random.default_rng(seed)
        self.p = {
            "W1": rng.normal(0, 0.15, (N_IN, hidden)).astype(np.float32),
            "b1": np.zeros(hidden, np.float32),
            "W2": rng.normal(0, 0.2, (hidden, N_OUT)).astype(np.float32),
            "b2": np.zeros(N_OUT, np.float32),
        }
        self.m = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.t = 0
        self.games = 0           # self-play games seen so far
        self.hidden = hidden

    def weights(self):
        p = self.p
        return p["W1"], p["b1"], p["W2"], p["b2"]

    def train_batch(self, X, Y, lr):
        W1, b1, W2, b2 = self.weights()
        H = np.tanh(X @ W1 + b1)
        O = 1.0 / (1.0 + np.exp(-(H @ W2 + b2)))
        err = O - Y
        loss = float((err ** 2).mean())
        dZ2 = err * O * (1.0 - O) * (2.0 / err.size) * N_OUT
        dZ2 /= len(X)
        g = {"W2": H.T @ dZ2, "b2": dZ2.sum(0)}
        dZ1 = (dZ2 @ W2.T) * (1.0 - H * H)
        g["W1"] = X.T @ dZ1
        g["b1"] = dZ1.sum(0)
        self.t += 1
        b1c, b2c = 0.9, 0.999
        for k, grad in g.items():
            self.m[k] = b1c * self.m[k] + (1 - b1c) * grad
            self.v[k] = b2c * self.v[k] + (1 - b2c) * grad * grad
            mh = self.m[k] / (1 - b1c ** self.t)
            vh = self.v[k] / (1 - b2c ** self.t)
            self.p[k] -= (lr * mh / (np.sqrt(vh) + 1e-8)).astype(np.float32)
        return loss

    def save(self, path):
        d = {"p_" + k: v for k, v in self.p.items()}
        d.update({"m_" + k: v for k, v in self.m.items()})
        d.update({"v_" + k: v for k, v in self.v.items()})
        np.savez(path, t=self.t, games=self.games, hidden=self.hidden, **d)

    @classmethod
    def load(cls, path):
        z = np.load(path)
        net = cls(int(z["hidden"]))
        for k in net.p:
            net.p[k] = z["p_" + k]
            net.m[k] = z["m_" + k]
            net.v[k] = z["v_" + k]
        net.t = int(z["t"])
        net.games = int(z["games"])
        return net

    def export_json(self, path):
        W1, b1, W2, b2 = self.weights()
        meta = {"hidden": self.hidden, "games": self.games,
                "inputs": N_IN, "outputs": N_OUT}
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump({"W1": W1.tolist(), "b1": b1.tolist(),
                       "W2": W2.tolist(), "b2": b2.tolist(), "meta": meta}, f)
        os.replace(tmp, path)


# --------------------------------------------------------------------------
# Self-play (runs inside worker processes)
# --------------------------------------------------------------------------
def _feats(pos):
    idx, val = encode(pos)
    x = np.zeros(N_IN, np.float32)
    x[idx] = val
    return x


def _forward(W1, b1, W2, b2, X):
    H = np.tanh(X @ W1 + b1)
    return 1.0 / (1.0 + np.exp(-(H @ W2 + b2)))


def _flip(o):
    return np.array([1.0 - o[0], o[3], o[4], o[1], o[2]], np.float32)


def play_one(weights, rng, lam, eps):
    """One self-play game -> (X, Y, plies) or None if it ran too long.

    Every state is stored from the viewpoint of the side on roll.
    """
    W1, b1, W2, b2 = weights
    pos = opening_position()
    states = [_feats(pos)]
    vals = [None]                     # network output for states[t], t >= 1
    final = None
    for _ in range(MAX_PLIES):
        d1, d2 = rng.randint(1, 6), rng.randint(1, 6)
        plays = generate_plays(pos, d1, d2)
        if not plays:                 # dance / pass
            nxt = pos.flipped()
            x = _feats(nxt)
            o = _forward(W1, b1, W2, b2, x[None])[0]
        else:
            win = [p for p in plays if p.pos.off_me >= 15]
            if win:
                wpos = win[0].pos
                g = wpos.off_opp == 0
                b = g and (wpos.bar_opp > 0 or
                           any(wpos.board[i] < 0 for i in range(6)))
                final = np.array([0, 0, 0, 1.0 if g else 0.0,
                                  1.0 if b else 0.0], np.float32)
                break
            nexts = [p.pos.flipped() for p in plays]
            X = np.stack([_feats(q) for q in nexts])
            O = _forward(W1, b1, W2, b2, X)
            # O is from the OPPONENT's view (he is on roll): I want the
            # position that is worst for him.
            E = (2 * O[:, 0] - 1) + (O[:, 1] - O[:, 3]) + (O[:, 2] - O[:, 4])
            k = rng.randrange(len(plays)) if rng.random() < eps \
                else int(np.argmin(E))
            nxt, x, o = nexts[k], X[k], O[k]
        states.append(x)
        vals.append(o)
        pos = nxt
    if final is None:
        return None
    n = len(states)
    G = np.zeros((n, N_OUT), np.float32)
    boot = final
    for t in range(n - 1, -1, -1):
        G[t] = _flip(boot)
        if t > 0:
            boot = (1 - lam) * vals[t] + lam * G[t]
    return np.stack(states), G, n


def selfplay_worker(job):
    weights, n_games, seed, lam, eps = job
    rng = random.Random(seed)
    Xs, Ys, plies, done = [], [], 0, 0
    for _ in range(n_games):
        r = play_one(weights, rng, lam, eps)
        if r is None:
            continue
        Xs.append(r[0])
        Ys.append(r[1])
        plies += r[2]
        done += 1
    if not Xs:
        return np.zeros((0, N_IN), np.float32), np.zeros((0, N_OUT),
                                                         np.float32), 0, 0
    return np.concatenate(Xs), np.concatenate(Ys), done, plies


# --------------------------------------------------------------------------
# Training loop
# --------------------------------------------------------------------------
def train_main():
    if np is None:
        sys.exit("Training needs NumPy:  pip install numpy")
    ap = argparse.ArgumentParser(description=TRAIN_DOC,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--workers", type=int,
                    default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--games-per-iter", type=int, default=48,
                    help="self-play games between weight updates")
    ap.add_argument("--iters", type=int, default=0,
                    help="stop after this many iterations (0 = until Ctrl+C)")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lam", type=float, default=0.7,
                    help="TD(lambda) trace decay, 0..1")
    ap.add_argument("--eps", type=float, default=0.02,
                    help="chance of a random exploratory move")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--bench-every", type=int, default=10,
                    help="every N iterations play the net vs random (0 = off)")
    ap.add_argument("--bench-games", type=int, default=40)
    ap.add_argument("--out", default=os.path.join(HERE, "net.npz"))
    ap.add_argument("--json", default=NETFILE)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    net = Net.load(args.resume) if args.resume else Net(args.hidden, args.seed)
    print("hidden=%d  workers=%d  games/iter=%d  lr=%g  lambda=%g  "
          "(starting at %d games)" % (net.hidden, args.workers,
                                      args.games_per_iter, args.lr, args.lam,
                                      net.games))
    pool = mp.Pool(args.workers) if args.workers > 1 else None
    rng = random.Random(args.seed + net.games)
    np_rng = np.random.default_rng(args.seed + net.games)
    it = 0
    t_start = time.time()
    try:
        while args.iters == 0 or it < args.iters:
            it += 1
            t0 = time.time()
            w = tuple(a.copy() for a in net.weights())
            per = max(1, args.games_per_iter // args.workers)
            jobs = [(w, per, rng.getrandbits(32), args.lam, args.eps)
                    for _ in range(args.workers)]
            res = pool.map(selfplay_worker, jobs) if pool else \
                [selfplay_worker(j) for j in jobs]
            X = np.concatenate([r[0] for r in res])
            Y = np.concatenate([r[1] for r in res])
            games = sum(r[2] for r in res)
            plies = sum(r[3] for r in res)
            t1 = time.time()
            losses = []
            for _ in range(args.epochs):
                order = np_rng.permutation(len(X))
                for s in range(0, len(X), args.batch):
                    sel = order[s:s + args.batch]
                    losses.append(net.train_batch(X[sel], Y[sel], args.lr))
            net.games += games
            net.save(args.out)
            net.export_json(args.json)
            line = ("iter %4d | games %7d | %5.1f plies/game | loss %.4f | "
                    "play %.1fs (%.1f games/s) learn %.1fs"
                    % (it, net.games, plies / max(1, games),
                       float(np.mean(losses)), t1 - t0,
                       games / max(1e-9, t1 - t0), time.time() - t1))
            if args.bench_every and it % args.bench_every == 0:
                r = match(args.json, "random", args.bench_games,
                                seed=it)
                line += " | vs random: %.0f%% wins" % r["win_pct"]
            print(line, flush=True)
    except KeyboardInterrupt:
        print("\nInterrupted: saving.")
    finally:
        if pool:
            pool.terminate()
        net.save(args.out)
        net.export_json(args.json)
        print("Saved %s and %s after %d games (%.1f min)."
              % (args.out, args.json, net.games,
                 (time.time() - t_start) / 60))


# ==========================================================================
# 5. TESTS
# ==========================================================================
def blot_position(d):
    """My lone blot is d pips in front of a single opponent checker."""
    p = Position()
    p.board[0] = -1          # opponent checker (moves toward higher index)
    p.board[d] = 1           # my blot
    if d != 23:
        p.board[23] = 2      # my other checkers, out of the way
    return p


def test_shot_table():
    # Classic open-board direct+indirect shot counts (out of 36)
    expected = {1: 11, 2: 12, 3: 14, 4: 15, 5: 15, 6: 17, 7: 6, 8: 6, 9: 5,
                10: 3, 11: 2, 12: 3, 13: 0, 14: 0, 15: 1, 16: 1, 17: 0,
                18: 1, 19: 0, 20: 1, 21: 0}
    for d, n in expected.items():
        got = hit_stats(blot_position(d))[0]
        assert got == n, "distance %d: expected %d got %d" % (d, n, got)
    print("shot table OK (distances 1-21)")


def test_forced_rules():
    # bar entry blocked -> no moves
    p = Position()
    p.bar_me = 1
    p.board[24 - 3] = -2
    assert generate_plays(p, 3, 3) == []
    # only one die playable and both individually playable -> larger die
    p = Position()
    p.board[10] = 1
    p.board[3] = -2
    plays = generate_plays(p, 3, 4)
    assert len(plays) == 1 and plays[0].steps[0][:2] == (10, 6), plays[0].steps
    # bear off with oversize die uses highest checker
    p = Position()
    p.board[2] = 2
    p.board[1] = 1
    plays = generate_plays(p, 6, 5)
    assert all(pl.pos.off_me == 2 for pl in plays)
    # cannot bear off while a checker is outside home
    p = Position()
    p.board[2] = 2
    p.board[8] = 1
    for pl in generate_plays(p, 2, 1):      # cannot get home with 2-1
        assert pl.pos.off_me == 0
    # 6-5: bearing off is legal only after the 6 brings the checker home
    for pl in generate_plays(p, 6, 5):
        if pl.pos.off_me:
            assert pl.steps[0][:2] == (8, 2), pl.steps
    print("forced-move rules OK")


def test_opening_roll_count():
    # 3-1 from the start has 15 distinct legal plays? just check sane range
    n = len(generate_plays(opening_position(), 3, 1))
    assert 10 <= n <= 30, n
    print("opening 3-1 distinct plays:", n)


def random_position(rng):
    pts = list(range(24))
    rng.shuffle(pts)
    mine = pts[:rng.randint(4, 8)]
    theirs = pts[8:8 + rng.randint(4, 8)]
    p = Position()
    p.bar_me = rng.choice([0, 0, 0, 1, 2])
    p.bar_opp = rng.choice([0, 0, 0, 1])
    for side, pts_, bar in ((1, mine, p.bar_me), (-1, theirs, p.bar_opp)):
        left = 15 - bar
        for i in pts_:
            p.board[i] = side
            left -= 1
        while left > 0:
            p.board[rng.choice(pts_)] += side
            left -= 1
    return p


def exact_hits(pos):
    f = pos.flipped()
    n = 0
    for a, c, w in ROLLS:
        plays = generate_plays(f, a, c)
        if any(pl.pos.bar_opp > f.bar_opp for pl in plays):
            n += w
    return n


def test_fast_vs_bruteforce():
    rng = random.Random(7)
    bad = 0
    total = 400
    worst = 0
    for _ in range(total):
        p = random_position(rng)
        fast = hit_stats(p)[0]
        slow = exact_hits(p)
        if fast != slow:
            bad += 1
            worst = max(worst, abs(fast - slow))
    print("fast shot counter vs brute force: %d/%d positions differ "
          "(max gap %d/36)" % (bad, total, worst))
    assert bad <= total * 0.03


OPENING_BOOK = {
    (3, 1): "8/5 6/5",
    (4, 2): "8/4 6/4",
    (6, 1): "13/7 8/7",
    (5, 3): "8/3 6/3",
    (6, 5): "24/13",
    (5, 5): "13/3(2)",
    (6, 6): "24/18(2) 13/7(2)",
    (4, 4): "24/20(2) 13/9(2)",
    (3, 3): "8/5(2) 6/3(2)",
    (2, 2): "13/11(2) 6/4(2)",
    (1, 1): "8/7(2) 6/5(2)",
}


def test_opening_book(depth):
    pos = opening_position()
    wrong = []
    t0 = time.time()
    for (a, b), want in OPENING_BOOK.items():
        c = analyze(pos, a, b, depth=depth)
        got = c[0].notation
        if got != want:
            wrong.append(((a, b), want, got))
    dt = time.time() - t0
    print("opening book, depth %d: %d/%d match (%.1fs)" %
          (depth, len(OPENING_BOOK) - len(wrong), len(OPENING_BOOK), dt))
    for w in wrong:
        print("   roll %s: book %s, engine %s" % w)
    return wrong


def test_editing():
    p = Position()
    assert edit_point(p, 5, "L", 1) and p.board[5] == 1
    assert not edit_point(p, 5, "R", 1)          # cannot stack on enemy
    assert edit_point(p, 6, "R", 1) and p.board[6] == -1
    assert edit_point(p, 6, "R", -1) and p.board[6] == 0
    for _ in range(14):
        assert edit_point(p, 0, "L", 1)
    assert not edit_point(p, 1, "L", 1)          # 15 cap
    assert not edit_bar(p, "L", 1) and not edit_off(p, "L", 1)
    assert edit_bar(p, "R", 1) and p.bar_opp == 1
    assert edit_off(p, "R", 1) and p.off_opp == 1
    assert count_side(p, "L") == 15
    print("editing helpers OK")


def test_refusals():
    # refusal messages name the real cause (Light tool on a Red point, etc.)
    q = opening_position()
    assert not edit_point(q, 11, "L", 1)
    msg = refusal_reason(q, "point", 11, "L", 1)
    assert "Point 12 holds Red" in msg and "Light button" in msg, msg
    assert not edit_point(q, 20, "R", 1)          # red already has 15
    assert "already has 15" in refusal_reason(q, "point", 20, "R", 1)
    assert "no Red checker on point 21" in refusal_reason(q, "point", 20,
                                                             "R", -1)
    print("refusal messages OK")


def bearoff_position(rng):
    """Light mostly/all in the home board (some already off), Red anywhere."""
    p = Position()
    p.off_me = rng.choice([0, 0, 3, 6, 9])
    left = 15 - p.off_me
    if rng.random() < 0.8:                    # 80%: everyone home -> bear-off
        for _ in range(left):
            p.board[min(5, int(rng.expovariate(0.5)))] += 1
    else:                                     # a straggler outside
        for _ in range(left - 1):
            p.board[rng.randint(0, 5)] += 1
        p.board[rng.randint(6, 12)] += 1
    p.off_opp = rng.choice([0, 0, 5])
    left = 15 - p.off_opp
    spots = [i for i in range(6, 24)]
    for _ in range(left):
        i = rng.choice(spots)
        if p.board[i] <= 0:
            p.board[i] -= 1
    # fix count if the loop skipped (cannot stack on Light checkers)
    while -sum(x for x in p.board if x < 0) + p.off_opp < 15:
        i = rng.choice(spots)
        if p.board[i] <= 0:
            p.board[i] -= 1
    return p


def turn_finals(pos, d1, d2):
    """End positions reachable by walking EVERY legal Turn sequence."""
    finals, seen = set(), set()
    t = Turn(pos, d1, d2)

    def walk():
        key = (t.pos.key(), tuple(sorted(t.remaining)))
        if key in seen:
            return
        seen.add(key)
        moves = t.legal_moves()
        if not moves:
            assert t.finished(), "stuck before using the maximum dice"
            finals.add(t.pos.key())
            return
        for m in moves:
            t.play(*m)
            walk()
            t.undo()
    walk()
    return finals, t.total


def test_turn_matches_generator():
    """The manual-play rules must allow exactly the plays the generator finds,
    on ordinary, bar-entry and bear-off positions, with doubles included."""
    rng = random.Random(2026)
    checked = 0
    for n in range(700):
        if n % 3 == 0:
            p = bearoff_position(rng)
        else:
            p = random_position(rng)
        if validate(p):
            continue
        d1, d2 = rng.randint(1, 6), rng.randint(1, 6)
        finals, total = turn_finals(p, d1, d2)
        plays = generate_plays(p, d1, d2)
        want = {pl.pos.key() for pl in plays} if plays else {p.key()}
        assert finals == want, (n, d1, d2, len(finals), len(want))
        if plays:
            assert all(len(pl.steps) == total for pl in plays)
        checked += 1
    assert checked > 600, checked
    print("manual-play rules match the move generator on %d random "
          "positions (bar, bear-off and doubles included)" % checked)


def test_turn_specific_rules():
    # must enter from the bar before anything else
    p = Position(bar_me=1)
    p.board[10] = 2; p.board[15] = -3
    t = Turn(p, 3, 5)
    assert all(m[0] == 24 for m in t.legal_moves())
    # dance: entry points blocked -> no moves at all
    p = Position(bar_me=1)
    p.board[24 - 3] = -2; p.board[24 - 4] = -2; p.board[0] = 1
    t = Turn(p, 3, 4)
    assert t.total == 0 and t.finished() and t.legal_moves() == []
    # larger die rule: only one die playable, both fit alone -> must be larger
    p = Position(); p.board[10] = 1; p.board[3] = -2
    t = Turn(p, 3, 4)
    assert {m[2] for m in t.legal_moves()} == {4}, t.legal_moves()
    # cannot bear off with a checker outside the home board
    p = Position(); p.board[2] = 2; p.board[8] = 1
    t = Turn(p, 2, 1)
    assert not any(m[1] == -1 for m in t.legal_moves())
    # illegal move is rejected, undo restores
    t = Turn(opening_position(), 3, 1)
    try:
        t.play(23, 0, 3)
        assert False, "illegal move accepted"
    except ValueError:
        pass
    before = t.pos.key()
    t.play(7, 4, 3); t.play(5, 4, 1)
    assert t.finished() and t.notation() == "8/5 6/5"
    t.undo(); t.undo()
    assert t.pos.key() == before and not t.finished()
    print("specific manual-play rules OK")


def test_dance():
    p = Position(bar_opp=1)
    assert dance_rolls(opening_position()) is None
    for x in range(5):                       # close points 1-5, leave 6 open
        p.board[x] = 2
    p.board[12] = 5
    assert dance_rolls(p) == 25           # only a 6 enters: 11 of 36 roll one
    q = Position(bar_opp=1)
    for x in range(6):
        q.board[x] = 2
    q.board[12] = 3
    assert dance_rolls(q) == 36
    print("dance probabilities OK")


def test_rate_play():
    start = opening_position()
    cands = analyze(start, 3, 1, depth=2)
    best = cands[0]
    r = rate_play(start, 3, 1, best.pos)
    assert r["rank"] == 1 and r["loss"] == 0 and r["n"] == len(cands)
    assert verdict(r["loss"], r["rank"]) == "Best move"
    head, detail = rating_text(r)
    assert "Your play" in head and "Best move" in detail, (head, detail)
    # the weakest play by 1-ply is rated worse, and is still scored at 2-ply
    worst = cands[-1]
    w = rate_play(start, 3, 1, worst.pos)
    assert w["rank"] > 1 and w["loss"] > 0 and w["mine"].ply == 2
    assert w["rank"] <= w["scored"] <= w["n"]
    assert w["best"].notation == best.notation
    head, detail = rating_text(w)
    assert "behind the best play" in detail and best.notation in detail
    # rating is consistent with analyze for plays that were scored at 2-ply
    for c in cands[:4]:
        assert abs(rate_play(start, 3, 1, c.pos)["mine"].equity
                   - c.equity) < 1e-12
    # an unreachable position is not a legal play
    assert rate_play(start, 3, 1, Position()) is None
    # forced move: one legal play only
    p = Position(); p.board[10] = 1; p.board[3] = -2
    plays = generate_plays(p, 3, 4)
    assert len(plays) == 1
    f = rate_play(p, 3, 4, plays[0].pos)
    assert f["n"] == 1 and "Forced" in rating_text(f)[0]
    # grade boundaries
    assert [verdict(x, 2) for x in (0.0, 0.01, 0.04, 0.08, 0.2)] == [
        "Essentially equal", "Good", "Inaccuracy", "Mistake", "Blunder"]
    print("play rating OK (%d legal plays, worst play loses %.3f equity)"
          % (r["n"], w["loss"]))


def test_smoke_midgame():
    rng = random.Random(3)
    t0 = time.time()
    for _ in range(25):
        p = random_position(rng)
        a, b = rng.randint(1, 6), rng.randint(1, 6)
        c = analyze(p, a, b, depth=2)
        for cand in c:
            assert not validate(cand.pos), cand.notation
    print("25 random positions analysed at 2-ply, checker counts conserved"
          " (%.1fs, %.2fs each)" % (time.time() - t0, (time.time() - t0) / 25))


def test_probs_flip_is_involution():
    o = [0.6, 0.2, 0.05, 0.1, 0.01]
    assert np.allclose(flip_probs(flip_probs(o)), o)
    # symmetric position -> equity of flipped view is the negative
    assert abs(equity(o) + equity(flip_probs(o))) < 1e-12
    print("probability flip OK")


def test_terminal_points():
    p = Position(off_me=15)
    p.board[10] = -2
    assert terminal_points(p) == 2.0            # gammon
    p.board[3] = -1
    assert terminal_points(p) == 3.0            # checker in my home
    p = Position(off_me=15, off_opp=1)
    assert terminal_points(p) == 1.0
    print("terminal scoring OK")


def test_numpy_matches_pure_python():
    net = Net(hidden=16, seed=3)
    d = {"W1": net.p["W1"].tolist(), "b1": net.p["b1"].tolist(),
         "W2": net.p["W2"].tolist(), "b2": net.p["b2"].tolist()}
    py = PyNet(d["W1"], d["b1"], d["W2"], d["b2"])
    rng = random.Random(5)
    worst = 0.0
    for _ in range(200):
        pos = random_position(rng)
        a = _forward(*net.weights(), _feats(pos)[None])[0]
        b = py.probs(pos)
        worst = max(worst, float(np.abs(a - np.array(b)).max()))
    assert worst < 1e-4, worst
    print("NumPy and pure-Python forward passes agree (max diff %.1e)" % worst)


def test_lambda_returns_and_game():
    net = Net(hidden=8, seed=1)
    rng = random.Random(11)
    r = play_one(net.weights(), rng, 0.7, 0.0)
    assert r is not None, "game exceeded MAX_PLIES"
    X, G, n = r
    assert X.shape == (n, N_IN) and G.shape == (n, 5)
    assert np.all(G >= -1e-6) and np.all(G <= 1 + 1e-6)
    # the very last state belongs to the loser's opponent's turn: the side
    # on roll there is about to win -> target win prob must be exactly 1
    assert abs(G[-1][0] - 1.0) < 1e-6, G[-1]
    print("self-play game OK (%d plies), final target %s" %
          (n, np.round(G[-1], 2)))


def test_learning_signal():
    """A few hundred games must reduce the loss on fresh self-play data."""
    net = Net(hidden=16, seed=2)
    rng = random.Random(4)
    def batch(n):
        Xs, Ys = [], []
        for _ in range(n):
            r = play_one(net.weights(), rng, 0.7, 0.05)
            if r:
                Xs.append(r[0]); Ys.append(r[1])
        return np.concatenate(Xs), np.concatenate(Ys)
    X, Y = batch(20)
    first = np.mean([net.train_batch(X[i:i + 128], Y[i:i + 128], 3e-3)
                     for i in range(0, len(X), 128)])
    for _ in range(30):
        for i in range(0, len(X), 128):
            last = net.train_batch(X[i:i + 128], Y[i:i + 128], 3e-3)
    assert last < first, (first, last)
    print("optimiser reduces loss: %.4f -> %.4f" % (first, last))


def test_engine_hook_and_export():
    net = Net(hidden=16, seed=9)
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "net.json")
        net.export_json(path)
        py = load(path)
    set_net(py)
    try:
        cands = analyze(opening_position(), 3, 1, depth=2)
        assert cands and using_net()
        assert "equity" in score_text(cands[0])
        for c in cands:
            assert not validate(c.pos)
    finally:
        set_net(None)
    assert not using_net()
    print("engine hook + JSON round trip OK (%d candidates)" % len(cands))


# ==========================================================================
# 6. KIVY TOUCH APP
# ==========================================================================

def run_app():
    """Launch the Kivy touch app (needs:  pip install kivy)."""
    from kivy.app import App
    from kivy.clock import Clock
    from kivy.core.text import Label as CoreLabel
    from kivy.core.window import Window
    from kivy.graphics import Color, Ellipse, Rectangle, Triangle
    from kivy.metrics import dp, sp
    from kivy.uix.boxlayout import BoxLayout
    from kivy.uix.button import Button
    from kivy.uix.gridlayout import GridLayout
    from kivy.uix.label import Label
    from kivy.uix.scrollview import ScrollView
    from kivy.uix.togglebutton import ToggleButton
    from kivy.uix.widget import Widget
    import kivy.utils as kivy_utils
    platform = getattr(kivy_utils, "platform", "linux")  # noqa

    BG = (0.09, 0.11, 0.13, 1)
    FELT = (0.10, 0.30, 0.22, 1)
    BAR = (0.28, 0.18, 0.10, 1)
    TRI_A = (0.72, 0.58, 0.38, 1)
    TRI_B = (0.42, 0.26, 0.16, 1)
    LIGHT = (0.96, 0.93, 0.84, 1)
    RED = (0.78, 0.14, 0.14, 1)
    INK = (0.08, 0.08, 0.08, 1)
    COLS = 14          # 6 points | bar | 6 points | off-tray


    def _tex(text, size, color=(1, 1, 1, 1)):
        lab = CoreLabel(text=text, font_size=size, color=color)
        lab.refresh()
        return lab.texture


    HELP_TEXT = """[b][size=20sp]How to use Backgammon Best Move[/size][/b]

    [b]What this app does[/b]
    Play backgammon by hand on the board, ask the engine for the best play, get your own plays graded, use the doubling cube, and compare the engine's equity with a program such as GNU Backgammon. You move BOTH sides yourself (Light and Red), so it also works as a companion while you play a game elsewhere.

    [b][size=16sp]1. Reading the screen[/size][/b]
    [b]Board.[/b] Light (white) and Red (red) checkers keep their colours and places on screen at all times. Each point shows two numbers: Light's number in white (left) and Red's number in red (right). The side to move is drawn brighter. Notation such as 13/8 always uses the numbering of the side on roll.
    [b]BAR[/b] (centre column): a disc with a count shows checkers that were hit. [b]OFF[/b] (right column): a disc with a count shows checkers borne off.
    [b]Doubling cube[/b]: shown in the bar column (see section 8).
    [b]Status line[/b] (under the board): who is to move, both pip counts, how many of the 36 rolls hit a blot (Shots), the cube, and a hint or message (yellow means something was refused). Read it when something does not respond.

    [b][size=16sp]2. Quick start: playing a game[/size][/b]
    1. Press [b]Menu[/b], then tap [b]Opening position[/b] twice quickly. This sets up the starting position (one tap only shows a reminder, so a stray tap cannot wipe your board). The board returns by itself.
    2. Optionally press [b]Double[/b] before rolling (section 8).
    3. Press [b]Roll dice[/b] for a random roll, or tap a number in each of the Die 1 and Die 2 rows to enter a roll yourself (for example a roll from GNU Backgammon).
    4. Make sure the [b]Move[/b] button is selected. Tap one of your checkers: it lights up yellow and every legal destination turns green. Tap a green spot to move there.
    5. Play both dice. When the turn is complete the status line says so.
    6. Press [b]Switch turn[/b]. The other side is now on roll and the dice clear. Repeat from step 2.

    [b][size=16sp]3. Dice[/size][/b]
    [b]Roll dice[/b] picks two random dice. It will not roll in the middle of a turn: finish or Undo the move, then press Switch turn. Tapping a selected die again clears it. If you change the dice before moving, the turn simply restarts with the new roll. Doubles give four moves.

    [b][size=16sp]4. Moving checkers (Move mode)[/size][/b]
    Only legal moves are accepted. The app enforces every rule: you must enter from the bar first, use both dice whenever possible, use the larger die when only one can be played, and bear off only when all 15 checkers are home.
    [b]One die or several.[/b] After you pick up a checker, green spots include places reachable with one die and places reachable by using several dice in a row. Tap the final spot, for example 13/8 with a 4-1, and the app plays both steps.
    [b]Bar.[/b] If you have a checker on the bar, tap the bar disc first, then the entry point.
    [b]Bearing off.[/b] Pick up a checker, then tap the OFF column (it turns green when legal).
    [b]Hitting.[/b] Move onto a single opposing checker (a blot) and it goes to the bar.
    [b]Cancel a selection[/b] by tapping the same checker again.
    [b]Not legal?[/b] The status line says why and lists the spots the checker can reach, for example "9 (4)" or "8 (4+1)".
    [b]Undo[/b] takes back your last single move; press it again to go further back, including after a completed turn (before you press Switch turn).

    [b][size=16sp]5. ANALYZE: the engine's best play[/size][/b]
    Set the dice, then press [b]ANALYZE[/b] BEFORE you move. The [b]Moves page[/b] opens full screen and lists candidate plays, best first, with:
    - the equity or win chance (see section 9) for the side on roll
    - whether the play leaves blots and how many
    - "2-ply": the engine looked at your play and the opponent's best reply to each of the 21 possible rolls
    Tap any line to [b]preview[/b] that position: the page closes and the board shows the result (a banner says PREVIEW). The [b]Moves[/b] button reopens the list. Then either:
    - press [b]Switch turn[/b] to PLAY that line and hand over to the other side, or
    - press [b]Reset view[/b] (the Moves button changes to Reset view while you preview) to cancel the preview.
    The top line is "Best for Light" or "Best for Red". If the opponent has a checker on the bar, the list also shows how often it dances (fails to enter).
    ANALYZE is refused after you have started moving; press Undo until the board is back at the start.

    [b][size=16sp]6. Your play is graded[/size][/b]
    When you finish a turn by moving the checkers yourself, the app compares your play with the engine's candidates and shows:
    - your rank among the engine's best candidates
    - how far behind the best play you were (equity, or win % in heuristic mode)
    - a verdict: Best move, Essentially equal, Good, Inaccuracy, Mistake or Blunder
    - your play highlighted in orange ("YOUR PLAY"); tap any line to preview it
    - "Forced" when only one legal play existed
    Grades are only as good as the evaluator. Differences under about 0.02 equity are within its margin of error.

    [b][size=16sp]7. Switch turn[/size][/b]
    Hands the roll to the other side without changing the board. It is refused while dice remain unplayed (finish or Undo first), while a double is pending, or after the game is over. It clears the dice and shows how your last play was graded.

    [b][size=16sp]8. The doubling cube[/size][/b]
    [b]Centred.[/b] The cube starts in the middle of the bar column showing 64 (value 1, either side may double). After a take it moves to the taker's end: Light's end at the bottom, Red's end at the top.
    [b]Double.[/b] The side on roll may press Double only BEFORE moving, and only if the cube is centred or that side owns it. If dice are already showing, Double clears them for you (a double comes before the roll) and you roll again after the take. The cube shows the new value in orange in the middle and the status line says it is offered.
    [b]Take or Pass.[/b] While a double is pending, nothing else works until the other side presses [b]Take[/b] (play on for the doubled stake and own the cube) or [b]Pass[/b] (give up the game and lose the current cube value). After a take, the doubler rolls. [b]Undo[/b] steps back over a Double, Take or Pass (until you roll or press Switch turn), so a mistaken tap never ends the game.
    [b]Redouble.[/b] Only the owner may redouble. The cube stops at 64.
    [b]Scoring.[/b] Game points are 1 (single), 2 (gammon: loser has borne off none) or 3 (backgammon: loser also has a checker on the bar or in the winner's home board), multiplied by the cube. This is money-style play: there is no Crawford rule and no Jacoby rule.
    The app does not advise on cube decisions; the engine is cubeless.

    [b][size=16sp]9. Equity and the evaluator[/size][/b]
    [b]Equity[/b] is the expected result of a game for the side on roll, in points, with no cube: +1.0 means winning a single game for sure, -1.0 losing one, and gammons count extra. It is shown with the neural net.
    [b]Eval: Neural / Eval: Heuristic[/b] (button) switches the evaluator. Neural uses the trained network (net.json must sit next to the program). Heuristic is a simpler hand-made formula that reports win % and is rougher.
    [b]Comparing with GNU Backgammon.[/b] Enter the same position and roll in both, then compare the best move and the equity (use GNU's cubeless money equity). Expect agreement on most ordinary plays and differences of a few hundredths of a point, sometimes more. The network is small and was trained by self-play; it is not a substitute for a GNU rollout.

    [b][size=16sp]10. Setting up positions (Add / Remove)[/size][/b]
    Use this to copy a position from another program or to practise a position.
    1. Choose the colour: [b]Light[/b] or [b]Red[/b].
    2. Choose [b]Add[/b] or [b]Remove[/b].
    3. Tap a point to add or remove one checker of that colour. Tap the BAR or OFF column to add or remove checkers there.
    Each side can have at most 15 checkers in total. Fix any problem the status line reports (for example more than 15 checkers) before analysing. In the [b]Menu[/b], [b]Clear board[/b] (tap twice) empties the board and resets the cube; [b]Opening position[/b] (tap twice) restores the starting position and resets the cube. Switch back to [b]Move[/b] to play. Edits always show the real board, so they also cancel a preview.

    [b][size=16sp]11. End of the game[/size][/b]
    The game ends when one side has borne off all 15 checkers, or when a double is passed. The status line shows the winner and points; moves, rolling, analysing, doubling and Switch turn are then blocked. [b]Undo[/b] reopens a game if you want to change the last play. Press [b]Menu[/b], then [b]Opening position[/b] twice, to start a new game.

    [b][size=16sp]12. Button reference[/size][/b]
    [b]Row 1:[/b] Light / Red choose the colour for editing; Add / Remove / Move choose what a tap on the board does.
    [b]Row 2:[/b] Double / Take / Pass: the doubling cube. Menu: Opening position and Clear board (tap twice), Eval (neural or heuristic), Help.
    [b]Die 1, Die 2:[/b] enter the roll by hand.
    [b]Bottom row:[/b] ANALYZE: best plays for the current position and roll (opens the Moves page). Roll dice: random roll. Moves: reopen the list (it becomes Reset view while a line is previewed). Undo: take back the last move. Switch turn: pass the roll to the other side (plays a previewed line).

    [b][size=16sp]13. Troubleshooting[/size][/b]
    [b]Nothing happens when I tap a checker.[/b] Check the status line: you may be in Add or Remove mode, the dice may not be chosen, it may be the other side's turn (press Switch turn), a double may be pending, or the game may be over.
    [b]"Pick both dice first".[/b] Move mode needs the roll before it can know what is legal.
    [b]I cannot double.[/b] Double is greyed out once a checker has moved (Undo the move first), while an analysis is running, while a double is pending, and when the other side owns the cube (only the owner may redouble: press Switch turn to hand over). Read the yellow line in the status area for the exact reason.
    [b]ANALYZE ignores something.[/b] Make sure the board shows the real position and the right side is on roll; bar checkers are always taken into account.
    [b]No neural network.[/b] If net.json is missing the app uses the heuristic evaluator.

    [b]Good luck, and enjoy the game![/b]
    """


    class BoardView(Widget):
        def __init__(self, app, **kw):
            super().__init__(**kw)
            self.app = app
            self.bind(pos=self.redraw, size=self.redraw)

        # ---- geometry -------------------------------------------------------
        def _geom(self):
            m = max(dp(12), self.height * 0.05)
            x0, y0 = self.x, self.y + m
            w, h = self.width, self.height - 2 * m
            return x0, y0, w, h, m, w / COLS

        @staticmethod
        def _col_of_point(p):
            idx = (p - 13) if p >= 13 else (12 - p)
            return idx if idx < 6 else idx + 1

        # ---- drawing --------------------------------------------------------
        def redraw(self, *_):
            self.canvas.clear()
            if self.width < 10:
                return
            pos = self.app.pos_view
            flip = self.app.flip          # Red to move: engine frame is mirrored
            if flip:
                pos = pos.flipped()       # draw in fixed colours (Light=white)
            x0, y0, w, h, m, cw = self._geom()
            half = h / 2.0
            # five checkers (10 radii) must fit inside half the board height
            r = min(cw * 0.46, half / 11.0)
            with self.canvas:
                Color(*FELT)
                Rectangle(pos=(x0, y0), size=(w, h))
                Color(*BAR)
                Rectangle(pos=(x0 + 6 * cw, y0), size=(cw, h))
                Rectangle(pos=(x0 + 13 * cw, y0), size=(cw, h))
                # triangles + numbers + checkers
                for p in range(1, 25):
                    col = self._col_of_point(p)
                    cx = x0 + col * cw + cw / 2
                    top = p >= 13
                    Color(*(TRI_A if p % 2 else TRI_B))
                    if top:
                        Triangle(points=[cx - cw / 2 + 2, y0 + h, cx + cw / 2 - 2,
                                         y0 + h, cx, y0 + h - half * 0.85])
                    else:
                        Triangle(points=[cx - cw / 2 + 2, y0, cx + cw / 2 - 2, y0,
                                         cx, y0 + half * 0.85])
                    # two numberings, fixed on screen: Light's (white) and Red's
                    # (red); the side to move is drawn brighter
                    ty = (y0 + h + m / 2) if top else (y0 - m / 2)
                    for num, tint, mine, dx in (
                            (p, (0.95, 0.95, 0.85), not flip, -0.24),
                            (25 - p, (1.0, 0.45, 0.45), flip, 0.24)):
                        a = 1.0 if mine else 0.42
                        t = _tex(str(num), sp(10), tint + (a,))
                        Color(1, 1, 1, 1)
                        Rectangle(texture=t, size=t.size,
                                  pos=(cx + dx * cw - t.width / 2,
                                       ty - t.height / 2))
                    n = pos.board[p - 1]
                    if n:
                        self._stack(cx, y0, h, r, abs(n), top,
                                    LIGHT if n > 0 else RED)
                # bar and tray: one disc with a count
                qy = h / 4.0
                self._badge(x0 + 6.5 * cw, y0 + 3 * qy, r, pos.bar_opp, RED)
                self._badge(x0 + 6.5 * cw, y0 + qy, r, pos.bar_me, LIGHT)
                self._badge(x0 + 13.5 * cw, y0 + 3 * qy, r, pos.off_opp, RED)
                self._badge(x0 + 13.5 * cw, y0 + qy, r, pos.off_me, LIGHT)
                cube_mid = self.app.cube_owner is None or \
                    self.app.cube_offer is not None
                for cxx, lab in ((6.5, "BAR"), (13.5, "OFF")):
                    if lab == "BAR" and cube_mid:
                        continue            # the cube sits in the middle
                    t = _tex(lab, sp(10), (0.9, 0.8, 0.6, 1))
                    Color(1, 1, 1, 1)
                    Rectangle(texture=t, size=t.size,
                              pos=(x0 + cxx * cw - t.width / 2,
                                   y0 + h / 2 - t.height / 2))
                self._cube(x0 + 6.5 * cw, y0, h, cw)
                # legal destinations of the picked-up checker (green)
                if not self.app.previewing:
                    for dst in self.app.targets:
                        Color(0.3, 1.0, 0.4, 0.32)
                        if dst == -1:
                            Rectangle(pos=(x0 + 13 * cw, y0 + (half if flip else 0)),
                                      size=(cw, half))
                        else:
                            ad = 23 - dst if flip else dst
                            Rectangle(
                                pos=(x0 + self._col_of_point(ad + 1) * cw,
                                     y0 + (half if ad + 1 >= 13 else 0)),
                                size=(cw, half))
                # highlight the checker picked up in Move mode
                sel = self.app.sel
                if sel is not None and not self.app.previewing:
                    kind, i, side = sel
                    Color(1, 0.9, 0.2, 0.28)
                    if kind == "point":
                        ai = 23 - i if flip else i
                        top = (ai + 1) >= 13
                        Rectangle(pos=(x0 + self._col_of_point(ai + 1) * cw,
                                       y0 + (half if top else 0)),
                                  size=(cw, half))
                    else:
                        Rectangle(pos=(x0 + (6 if kind == "bar" else 13) * cw,
                                       y0 + (half if flip else 0)),
                                  size=(cw, half))

        def _disc(self, cx, cy, r, color):
            Color(0, 0, 0, 0.55)
            Ellipse(pos=(cx - r, cy - r), size=(2 * r, 2 * r))
            Color(*color)
            Ellipse(pos=(cx - r + 1.5, cy - r + 1.5), size=(2 * r - 3, 2 * r - 3))

        def _stack(self, cx, y0, h, r, n, top, color):
            """Draw ALL n checkers; overlap them when the point is crowded."""
            avail = h / 2.0 * 0.96                  # room measured from the base
            step = 2 * r if 2 * r * n <= avail else (avail - 2 * r) / (n - 1)
            cy = y0
            for k in range(n):
                off = r + k * step
                cy = (y0 + h - off) if top else (y0 + off)
                self._disc(cx, cy, r, color)
            if n > 5:                               # count on the top checker
                t = _tex(str(n), sp(13), INK if color == LIGHT else (1, 1, 1, 1))
                Color(1, 1, 1, 1)
                Rectangle(texture=t, size=t.size,
                          pos=(cx - t.width / 2, cy - t.height / 2))

        def _cube(self, cx, y0, h, cw):
            """Doubling cube on the bar column: centred (shows 64), or at the
            owner's end; while a double is pending it sits mid-board, orange."""
            a = self.app
            side = min(cw * 0.78, h / 7.0)
            offer = a.cube_offer is not None
            val = a.cube_val * (2 if offer else 1)
            if offer:
                cy = y0 + h / 2
            elif a.cube_owner is None:
                cy, val = y0 + h / 2, 64
            elif a.cube_owner == "L":
                cy = y0 + side * 0.65
            else:
                cy = y0 + h - side * 0.65
            Color(1.0, 0.6, 0.15, 1) if offer else Color(0.93, 0.93, 0.88, 1)
            Rectangle(pos=(cx - side / 2, cy - side / 2), size=(side, side))
            Color(0.1, 0.1, 0.1, 1)
            t = _tex(str(val), sp(12 if val < 10 else 10), (0.1, 0.1, 0.1, 1))
            Color(1, 1, 1, 1)
            Rectangle(texture=t, size=t.size,
                      pos=(cx - t.width / 2, cy - t.height / 2))

        def _badge(self, cx, cy, r, n, color):
            if n <= 0:
                return
            self._disc(cx, cy, r, color)
            t = _tex(str(n), sp(13), INK)
            Color(1, 1, 1, 1)
            Rectangle(texture=t, size=t.size,
                      pos=(cx - t.width / 2, cy - t.height / 2))

        # ---- touch ----------------------------------------------------------
        def on_touch_down(self, touch):
            if not self.collide_point(*touch.pos):
                return super().on_touch_down(touch)
            # ignore right-click / scroll-wheel events from a desktop mouse;
            # finger touches on a phone carry no (or an odd) button name
            if getattr(touch, "button", None) in (
                    "right", "middle", "scrollup", "scrolldown", "scrollleft",
                    "scrollright"):
                return False
            x0, y0, w, h, m, cw = self._geom()
            col = int((touch.x - x0) // cw)
            col = max(0, min(COLS - 1, col))
            half = "R" if touch.y > y0 + h / 2 else "L"   # which half was tapped
            if col == 6:
                self.app.tap("bar", None, half)
            elif col == 13:
                self.app.tap("off", None, half)
            else:
                idx = col if col < 6 else col - 1       # 0..11 along the row
                top = touch.y > y0 + h / 2
                p = (13 + idx) if top else (12 - idx)
                self.app.tap("point", p - 1)
            return True


    class BGApp(App):
        title = "Backgammon Best Move"

        def build(self):
            Window.clearcolor = BG
            if platform in ("win", "linux", "macosx"):
                Window.size = (420, 780)          # phone-shaped preview on a PC
            self.pos_base = opening_position()
            self.pos_view = self.pos_base
            self.previewing = False
            self.flip = False        # True while Red is the side to move
            self.last_grade = ""
            self.cube_val, self.cube_owner = 1, None   # owner: None / "L" / "R"
            self.cube_offer = None      # side ("L"/"R") that has just doubled
            self.cube_result = None     # set when a double is passed
            self.cube_hist = []         # cube states Undo can step back to
            self.preview_cand = None  # analysis line currently shown on the board
            self.busy = False
            self.cands = []
            self.net = None
            try:
                if os.path.exists(NETFILE):
                    self.net = load(NETFILE)
                    set_net(self.net)
            except Exception:
                self.net = None            # fall back to the heuristic

            root = BoxLayout(orientation="vertical", padding=dp(6),
                             spacing=dp(4))
            self.board = BoardView(self, size_hint_y=1)
            root.add_widget(self.board)

            self.sel = None          # checker picked up in Move mode
            self.targets = []        # legal destinations of that checker
            self.turn = None         # Turn: the manual turn being played
            self.rating_token = None  # identifies the rating currently in flight
            self.note = ""           # last "why nothing happened" message
            self.message = ""        # last status message (shown under the board)
            self.page = None         # full-screen page currently open, if any
            self.status = Label(text="", size_hint_y=None, height=dp(70),
                                font_size=sp(13), halign="center",
                                valign="middle", markup=True)
            self.status.bind(size=lambda w, s: setattr(w, "text_size", s))
            root.add_widget(self.status)

            # tools: side + add/remove
            row = BoxLayout(size_hint_y=None, height=dp(42), spacing=dp(4))
            self.t_light = ToggleButton(text="Light", group="side",
                                        state="down", allow_no_selection=False)
            self.t_red = ToggleButton(text="Red", group="side",
                                      allow_no_selection=False)
            self.t_add = ToggleButton(text="Add", group="mode",
                                      allow_no_selection=False)
            self.t_rem = ToggleButton(text="Remove", group="mode",
                                      allow_no_selection=False)
            self.t_move = ToggleButton(text="Move", group="mode", state="down",
                                       allow_no_selection=False)   # default
            for b in (self.t_light, self.t_red, self.t_add, self.t_rem,
                      self.t_move):
                row.add_widget(b)
            root.add_widget(row)

            self.eval_btn = Button(text=self.eval_label())
            self.eval_btn.bind(on_release=lambda *_: self.do_toggle_eval())

            row = BoxLayout(size_hint_y=None, height=dp(42), spacing=dp(4))
            self.b_double = Button(text="Double", bold=True,
                                   background_color=(0.85, 0.5, 0.1, 1))
            self.b_take = Button(text="Take", bold=True,
                                 background_color=(0.2, 0.6, 0.3, 1))
            self.b_pass = Button(text="Pass", bold=True,
                                 background_color=(0.7, 0.25, 0.25, 1))
            self.b_help = Button(text="Help", bold=True,
                                 background_color=(0.3, 0.45, 0.8, 1))
            self.b_menu = Button(text="Menu", bold=True,
                                 background_color=(0.3, 0.45, 0.8, 1))
            for b, fn in ((self.b_double, self.do_double),
                          (self.b_take, self.do_take), (self.b_pass, self.do_pass),
                          (self.b_menu, self.open_menu)):
                b.bind(on_release=lambda _b, f=fn: f())
                row.add_widget(b)
            root.add_widget(row)

            # dice
            self.dice = {}
            for name in ("d1", "d2"):
                row = BoxLayout(size_hint_y=None, height=dp(36), spacing=dp(4))
                row.add_widget(Label(text="Die " + name[1], size_hint_x=0.9,
                                     font_size=sp(13)))
                for v in range(1, 7):
                    tb = ToggleButton(text=str(v), group=name)
                    tb.value = v
                    row.add_widget(tb)
                self.dice[name] = row
                root.add_widget(row)

            arow = BoxLayout(size_hint_y=None, height=dp(48), spacing=dp(3))
            self.go = Button(text="ANALYZE", bold=True, font_size=sp(13),
                             size_hint_x=1.25,
                             background_color=(0.1, 0.55, 0.35, 1))
            self.go.bind(on_release=lambda *_: self.do_analyze())
            roll = Button(text="Roll dice", bold=True, font_size=sp(13),
                          size_hint_x=1.1, background_color=(0.25, 0.4, 0.75, 1))
            roll.bind(on_release=lambda *_: self.do_roll())
            self.b_res = Button(text="Moves", font_size=sp(13))
            self.b_res.bind(on_release=lambda *_: self.do_results_button())
            undo = Button(text="Undo", font_size=sp(13))
            undo.bind(on_release=lambda *_: self.do_undo())
            sw = Button(text="Switch\nturn", font_size=sp(13), bold=True,
                        background_color=(0.55, 0.35, 0.15, 1))
            sw.bind(on_release=lambda *_: self.do_switch())
            for b in (self.go, roll, self.b_res, undo, sw):
                arow.add_widget(b)
            root.add_widget(arow)

            self.results = GridLayout(cols=1, size_hint_y=None, spacing=dp(3))
            self.results.bind(minimum_height=self.results.setter("height"))
            self.res_view = None      # the "Moves" page is built on first use
            self.say("Set up the board, choose both dice, press ANALYZE.")
            self.refresh()
            for b in (self.t_light, self.t_red, self.t_add, self.t_rem,
                      self.t_move):
                b.bind(state=self.on_tool_change)
            for row in self.dice.values():
                for tb in row.children:
                    if isinstance(tb, ToggleButton):
                        tb.bind(state=self.on_dice_change)
            self.root_view, self.help_view, self.menu_view = root, None, None
            return root

        # ---- full-screen pages (Menu, Moves, Help) ---------------------------
        def open_page(self, view):
            if self.page is None:                    # remember the board screen
                self._main_widgets = list(reversed(self.root_view.children))
            self.root_view.clear_widgets()
            self.root_view.add_widget(view)
            self.page = view

        def close_page(self):
            if self.page is None:
                return
            self.root_view.clear_widgets()
            for w in self._main_widgets:             # original order, same layout
                self.root_view.add_widget(w)
            self.page = None
            self.refresh()

        @staticmethod
        def _back_button(text, fn, colour=(0.2, 0.6, 0.3, 1)):
            b = Button(text=text, size_hint_y=None, height=dp(56), bold=True,
                       font_size=sp(15), background_color=colour)
            b.bind(on_release=lambda *_: fn())
            return b

        def open_menu(self):
            if self.menu_view is None:
                box = BoxLayout(orientation="vertical", padding=dp(10),
                                spacing=dp(8))
                self.menu_msg = Label(text="", size_hint_y=None, height=dp(48),
                                      font_size=sp(14), halign="center",
                                      valign="middle", color=(1, 0.8, 0.4, 1))
                self.menu_msg.bind(size=lambda w, s: setattr(w, "text_size", s))
                box.add_widget(Label(text="[b]Menu[/b]", markup=True,
                                     size_hint_y=None, height=dp(40),
                                     font_size=sp(20)))
                for text, fn in (("Opening position (tap twice)",
                                  self.menu_opening),
                                 ("Clear board (tap twice)", self.menu_clear),
                                 ("Help: how to use the app", self.show_help)):
                    b = Button(text=text, font_size=sp(15))
                    b.bind(on_release=lambda _b, f=fn: f())
                    box.add_widget(b)
                self.eval_btn.font_size = sp(15)
                box.add_widget(self.eval_btn)
                box.add_widget(self.menu_msg)
                box.add_widget(self._back_button("Back to the board",
                                                 self.close_page))
                self.menu_view = box
            self.menu_msg.text = ""
            self.open_page(self.menu_view)

        def menu_opening(self):
            if self._confirmed("Opening", "set up the opening position"):
                self.do_opening()
                self.close_page()
            else:
                self.menu_msg.text = self.note

        def menu_clear(self):
            if self._confirmed("Clear", "clear the board"):
                self.do_clear()
                self.close_page()
            else:
                self.menu_msg.text = self.note

        def show_help(self):
            if self.help_view is None:
                box = BoxLayout(orientation="vertical", padding=dp(8),
                                spacing=dp(6))
                sv = ScrollView(do_scroll_x=False)
                lab = Label(text=HELP_TEXT, markup=True, size_hint_y=None,
                            halign="left", valign="top", font_size=sp(15),
                            text_size=(max(Window.width - dp(40), 200), None))
                lab.bind(texture_size=lambda w, v: setattr(w, "height", v[1] + dp(20)))
                Window.bind(width=lambda w, v: setattr(
                    lab, "text_size", (max(v - dp(40), 200), None)))
                sv.add_widget(lab)
                box.add_widget(sv)
                box.add_widget(self._back_button(
                    "Close help and return to the board", self.close_page))
                self.help_view = box
            self.open_page(self.help_view)

        close_help = close_page

        def open_results(self):
            """The Moves page: the engine's candidate plays, full screen."""
            if self.res_view is None:
                box = BoxLayout(orientation="vertical", padding=dp(6),
                                spacing=dp(6))
                box.add_widget(self._back_button("Back to the board",
                                                 self.close_page))
                sv = ScrollView(do_scroll_x=False)
                sv.add_widget(self.results)
                box.add_widget(sv)
                self.res_view = box
            self.open_page(self.res_view)

        def do_results_button(self):
            if self.previewing:                      # button reads "Reset view"
                self.do_reset_view()
            elif self.cands:
                self.open_results()
            else:
                self.note = "No moves to show yet: press ANALYZE first."
                self.refresh()

        def preview_and_close(self, cand):
            self.preview(cand)
            self.close_page()

        # ---- helpers --------------------------------------------------------
        def game_over(self, pos=None):
            """None while the game is on; otherwise (winner, points, kind) once a
            side has borne off all 15 checkers (cubeless: 1 / 2 gammon / 3
            backgammon). `pos` is in the mover's frame, like pos_base."""
            if self.cube_result is not None:
                return self.cube_result
            p = self.pos_base if pos is None else pos
            if p.off_me == 15:
                winner, loser_off, loser_bar = self.me_name(), p.off_opp, p.bar_opp
                hit_home = any(x < 0 for x in p.board[0:6])
            elif p.off_opp == 15:
                winner, loser_off, loser_bar = self.opp_name(), p.off_me, p.bar_me
                hit_home = any(x > 0 for x in p.board[18:24])
            else:
                return None
            base, kind = (1, "single game")
            if loser_off == 0:
                base, kind = ((3, "backgammon") if loser_bar > 0 or hit_home
                              else (2, "gammon"))
            return winner, base * self.cube_val, kind

        def result_text(self, pos=None):
            g = self.game_over(pos)
            if g is None:
                return ""
            how = ("after the double was passed" if g[2] == "pass" else
                   "a %s%s" % (g[2], " x cube %d" % self.cube_val
                               if self.cube_val > 1 else ""))
            return "GAME OVER: %s wins %d point%s (%s). Menu > Opening to " \
                   "start a new game." % (g[0], g[1], "" if g[1] == 1 else "s", how)

        # ---- doubling cube ---------------------------------------------------
        @staticmethod
        def _name_of(side):
            return "Light" if side == "L" else "Red"

        def side_code(self):
            return "R" if self.flip else "L"

        def cube_text(self):
            if self.cube_offer is not None:
                return "Cube: %d OFFERED by %s" % (self.cube_val * 2,
                                                   self._name_of(self.cube_offer))
            if self.cube_owner is None:
                return "Cube: centred (1)"
            return "Cube: %d (%s)" % (self.cube_val, self._name_of(self.cube_owner))

        def cube_reset(self):
            self.cube_val, self.cube_owner = 1, None
            self.cube_offer, self.cube_result = None, None
            self.cube_hist = []

        # Doubling is normally done BEFORE the roll. If dice are already on the
        # screen (and no checker has moved) Double clears them for you and the
        # double goes ahead; set this to False to refuse instead.
        AUTO_CLEAR_DICE_ON_DOUBLE = True

        def _cube_push(self):
            """Remember the cube state so Undo can step back over Double, Take
            or Pass (an accidental tap must not end the game)."""
            self.cube_hist.append((self.cube_val, self.cube_owner,
                                   self.cube_offer, self.cube_result))

        def _cube_undo(self):
            if not self.cube_hist:
                return False
            (self.cube_val, self.cube_owner,
             self.cube_offer, self.cube_result) = self.cube_hist.pop()
            self.previewing, self.pos_view = False, self.pos_base
            self.sel, self.targets = None, []
            self.note = ("Undid the last cube action." if self.cube_offer is None
                         else "Back to the pending double: press Take or Pass, "
                              "or Undo again to withdraw it.")
            return True

        def _clear_dice(self):
            for row in self.dice.values():
                for tb in row.children:
                    if isinstance(tb, ToggleButton) and tb.state != "normal":
                        tb.state = "normal"

        def _offer_pending(self):
            if self.cube_offer is None:
                return False
            self.note = ("%s has doubled to %d: %s must press Take or Pass."
                         % (self._name_of(self.cube_offer), self.cube_val * 2,
                            self._name_of("R" if self.cube_offer == "L" else "L")))
            self.sel, self.targets = None, []
            return True

        def can_double(self):
            if self.game_over() or self.cube_offer is not None or self.busy:
                return False
            if self.cube_val >= 64:
                return False
            if self.cube_owner not in (None, self.side_code()):
                return False
            t = self.turn
            return not (t is not None and t.used)

        def do_double(self):
            if self.busy:
                self.note = "Wait for the analysis to finish before doubling."
            elif self.game_over():
                self.note = self.result_text()
            elif self.cube_offer is not None:
                self._offer_pending()
            elif self.cube_val >= 64:
                self.note = "The cube is already at 64."
            elif self.cube_owner not in (None, self.side_code()):
                self.note = ("%s owns the cube, so only %s may redouble."
                             % (self._name_of(self.cube_owner),
                                self._name_of(self.cube_owner)))
            elif self.turn is not None and self.turn.used:
                self.note = ("You can only double before moving. Undo the move "
                             "first.")
            elif (self.die("d1") is not None or self.die("d2") is not None) \
                    and not self.AUTO_CLEAR_DICE_ON_DOUBLE:
                self.note = ("Double BEFORE rolling: clear both dice (tap each "
                             "selected die) or press Switch turn first.")
            else:
                cleared = self.die("d1") is not None or self.die("d2") is not None
                if cleared:
                    self._clear_dice()      # fires on_dice_change: resets turn
                self._begin_edit()
                self._cube_push()
                self.cube_offer = self.side_code()
                self.sel, self.targets, self.turn = None, [], None
                who, other = (self._name_of(self.cube_offer),
                              self._name_of("R" if self.cube_offer == "L" else "L"))
                self.say("%s doubles to %d. %s: Take (play on for %d, you own the "
                         "cube) or Pass (lose %d)?%s"
                         % (who, self.cube_val * 2, other, self.cube_val * 2,
                            self.cube_val,
                            "\nDice cleared: a double comes before the roll."
                            if cleared else ""))
                self.note = ""
            self.refresh()

        def do_take(self):
            if self.cube_offer is None:
                self.note = "Nobody has doubled."
                self.refresh()
                return
            self._cube_push()
            doubler = self.cube_offer
            taker = "R" if doubler == "L" else "L"
            self.cube_val *= 2
            self.cube_owner, self.cube_offer = taker, None
            self.say("%s takes. The cube is at %d and %s owns it. %s to roll."
                     % (self._name_of(taker), self.cube_val, self._name_of(taker),
                        self._name_of(doubler)))
            self.refresh()

        def do_pass(self):
            if self.cube_offer is None:
                self.note = "Nobody has doubled."
                self.refresh()
                return
            self._cube_push()
            doubler = self.cube_offer
            self.cube_result = (self._name_of(doubler), self.cube_val, "pass")
            self.cube_offer = None
            self.say(self.result_text())
            self.refresh()

        def me_name(self):
            return "Red" if self.flip else "Light"

        def opp_name(self):
            return "Light" if self.flip else "Red"

        def side(self):
            return "L" if self.t_light.state == "down" else "R"

        def delta(self):
            return 1 if self.t_add.state == "down" else -1

        def mode(self):
            if self.t_move.state == "down":
                return "move"
            return "add" if self.t_add.state == "down" else "remove"

        def on_tool_change(self, *_):
            self.sel, self.targets, self.note, self.message = None, [], "", ""
            self.refresh()

        def on_dice_change(self, *_):
            """A new roll: any manual turn in progress is over."""
            self.cancel_rating()
            self.cube_hist = []                 # cube Undo only spans the cube
            self.turn, self.sel, self.targets, self.note = None, None, [], ""
            self.refresh()

        def do_roll(self):
            """Roll two random dice into the dice rows. Moves stay manual: you
            still tap the checkers (or ANALYZE) afterwards."""
            if self.busy:
                self.note = "Wait for the analysis to finish before rolling."
                self.refresh()
                return
            if self.game_over():
                self.note = self.result_text()
                self.refresh()
                return
            if self._offer_pending():
                self.refresh()
                return
            t = self.turn
            if t is not None and t.used:
                self.note = ("This turn is not over: finish or Undo your move, "
                             "then press Switch turn before rolling again."
                             if not t.finished() else
                             "Turn complete: press Switch turn before the next "
                             "roll (or Undo to change this one).")
                self.refresh()
                return
            d1, d2 = random.randint(1, 6), random.randint(1, 6)
            for name, v in (("d1", d1), ("d2", d2)):
                kids = [c for c in self.dice[name].children
                        if isinstance(c, ToggleButton)
                        and getattr(c, "value", None) is not None]
                for c in kids:
                    if c.value != v:
                        c.state = "normal"
                for c in kids:
                    if c.value == v:
                        c.state = "down"
            self.on_dice_change()               # fresh roll: reset turn state
            self.previewing = False
            self.say("%s rolled %d-%d. Tap a checker to move it, or press "
                     "ANALYZE." % (self.me_name(), d1, d2))
            self.refresh()

        def dice_left(self):
            if self.turn is not None:
                return " ".join(str(d) for d in sorted(self.turn.remaining,
                                                       reverse=True))
            d1, d2 = self.die("d1"), self.die("d2")
            if d1 is None or d2 is None:
                return "-"
            return " ".join(str(d) for d in ([d1] * 4 if d1 == d2 else [d1, d2]))

        def tool_hint(self):
            name = "Light" if self.side() == "L" else "Red"
            m = self.mode()
            if m == "move":
                if self.die("d1") is None or self.die("d2") is None:
                    return "Move plays legal moves only: pick both dice first."
                if self.turn is not None and self.turn.used and \
                        self.turn.finished():
                    return ("Turn complete. Undo, or press Switch turn to hand "
                            "over to %s." % self.opp_name())
                if self.sel is not None:
                    return ("Tap a green spot to move there (tap the checker "
                            "again to cancel). Dice left: %s." % self.dice_left())
                return ("%s to move: tap a %s checker to see its legal moves. "
                        "Dice left: %s." % (self.me_name(), self.me_name(),
                                            self.dice_left()))
            return "%s %s: tap a point to %s a %s checker." % (
                name, m, m, name)

        def die(self, name):
            for ch in self.dice[name].children:
                if isinstance(ch, ToggleButton) and ch.state == "down":
                    return ch.value
            return None

        def say(self, text):
            self.message = text
            self.results.clear_widgets()
            lab = Label(text=text, size_hint_y=None, height=dp(60),
                        font_size=sp(13), halign="center", valign="middle")
            lab.bind(size=lambda w, s: setattr(w, "text_size", s))
            self.results.add_widget(lab)
            if getattr(self, "b_res", None) is not None:
                self.refresh()

        def refresh(self):
            pos = self.pos_view
            me, opp = pip_counts(pos)
            nh, loss, nb = hit_stats(pos)
            mn, on = self.me_name(), self.opp_name()
            tag = ("  [b]PREVIEW (%s to roll)[/b]" % on) if self.previewing else ""
            probs = validate(pos)
            warn = ("  [color=ff8844]%s[/color]" % "; ".join(probs)) if probs \
                and not self.previewing else ""
            over = self.result_text(self.pos_view)
            if over:
                hint = "[color=ff6666][b]%s[/b][/color]" % over
            elif self.previewing:
                hint = ("Previewing this line. Press Switch turn to PLAY it and "
                        "hand over to %s, or Reset view to cancel." % on)
            elif self.note:
                hint = "[color=ffcc66]%s[/color]" % self.note
            elif self.message:
                hint = self.message
            else:
                hint = self.tool_hint()
            self.status.text = (
                "[b]%s[/b]   Pips %s %d / %s %d   Shots %d/36   %s%s%s\n%s"
                % ("Game over" if over else "%s to move" % mn, mn, me, on, opp,
                   nh, self.cube_text().replace("Cube: ", "Cube "), tag, warn,
                   hint))
            self.b_res.text = "Reset\nview" if self.previewing else "Moves"
            for b, ok in ((self.b_double, self.can_double()),
                          (self.b_take, self.cube_offer is not None),
                          (self.b_pass, self.cube_offer is not None)):
                b.disabled = not ok
            self.board.redraw()

        # ---- editing --------------------------------------------------------
        def _begin_edit(self):
            if self.previewing:
                self.previewing = False
                self.pos_view = self.pos_base
            return self.pos_base

        def tap(self, kind, idx=None, half=None):
            if self.busy:
                return
            pos = self._begin_edit()
            self.note = ""
            self.message = ""
            if self.mode() != "move" and self._offer_pending():
                self.refresh()      # no board editing while a double is pending
                return
            if self.flip:           # board is drawn in fixed colours
                if idx is not None:
                    idx = 23 - idx
                if half is not None:
                    half = "R" if half == "L" else "L"
            if self.mode() == "move":
                self._tap_move(pos, kind, idx, half)
            else:
                self.sel, self.targets, self.turn = None, [], None
                s, d = self.side(), self.delta()
                if self.flip:
                    s = "R" if s == "L" else "L"
                if kind == "point":
                    ok = edit_point(pos, idx, s, d)
                elif kind == "bar":
                    ok = edit_bar(pos, s, d)
                else:
                    ok = edit_off(pos, s, d)
                if not ok:
                    self.note = refusal_reason(pos, kind, idx, s, d)
            self.pos_view = self.pos_base
            self.refresh()

        @staticmethod
        def _spot(dst):
            return "off" if dst == -1 else str(dst + 1)

        @staticmethod
        def _reach(t, src):
            """Everywhere the checker on `src` can get with the dice left, using
            one die or several in a row (13/9/8 -> '13/8'). Maps destination to
            the shortest list of single-die steps; every step is a legal move."""
            best = {}

            def walk(cur, path):
                for m in t.legal_moves():
                    if m[0] != cur:
                        continue
                    step = path + [m]
                    if m[1] not in best or len(step) < len(best[m[1]]):
                        best[m[1]] = step
                    if m[1] != -1:
                        t.play(m[0], m[1], m[2])
                        walk(m[1], step)
                        t.undo()
            walk(src, [])
            return best

        def _tap_move(self, pos, kind, idx, half):
            """Move mode = real play for Light with the chosen dice. Only legal
            moves are accepted; tap a checker to see where it may go."""
            if self.game_over(pos):
                self.note = self.result_text(pos)
                self.sel, self.targets = None, []
                return
            if self._offer_pending():
                return
            d1, d2 = self.die("d1"), self.die("d2")
            if d1 is None or d2 is None:
                self.note = ("Pick both dice first: Move plays legal moves only, "
                             "so it needs the roll.")
                return
            probs = validate(pos)
            if probs:
                self.note = "Fix the board first: " + "; ".join(probs)
                return
            if self.turn is None:
                self.turn = Turn(pos, d1, d2)
                self.sel, self.targets = None, []
            t = self.turn
            if t.total == 0:
                self.note = "No legal move with %d-%d: you must pass." % (d1, d2)
                return
            if t.finished():
                self.note = ("Turn complete: %s. Undo to change it, or "
                             "press Switch turn for %s." % (t.notation() or "-",
                                                            self.opp_name()))
                return
            moves = t.legal_moves()
            tapped = idx if kind == "point" else (24 if kind == "bar" else -1)

            # a checker is already picked up: is this a legal place to put it?
            if self.sel is not None:
                src = 24 if self.sel[0] == "bar" else self.sel[1]
                if tapped == src and (kind != "bar" or half == "L"):
                    self.sel, self.targets = None, []          # cancel
                    return
                cand = [m for m in moves if m[0] == src and m[1] == tapped]
                reach = self._reach(t, src)
                if cand or tapped in reach:
                    steps = ([(src, tapped, min(m[2] for m in cand))] if cand
                             else reach[tapped])
                    hit = False
                    for a, b, die in steps:       # several dice = several steps
                        hit = t.play(a, b, die) or hit
                    self.pos_base = t.pos
                    self.sel, self.targets = None, []
                    if t.finished():
                        self.note = ("Turn complete: %s.%s Undo to change "
                                     "it, or press Switch turn for %s."
                                     % (t.notation(),
                                        " %s's checker is on the bar."
                                        % self.opp_name() if hit else "",
                                        self.opp_name()))
                        self.rate_turn()
                    else:
                        self.note = "Played %s.%s Dice left: %s." % (
                            t.notation(), " Hit!" if hit else "",
                            self.dice_left())
                    return
                own = (kind == "point" and pos.board[idx] > 0) or \
                      (kind == "bar" and half == "L" and pos.bar_me > 0)
                if not (own and any(m[0] == tapped for m in moves)):
                    opts = ", ".join(
                        "%s (%s)" % (self._spot(d), "+".join(str(x[2]) for x in p))
                        for d, p in sorted(self._reach(t, src).items(),
                                           key=lambda kv: -kv[0]))
                    self.note = ("Not legal. This checker can go to: %s."
                                 % (opts or "nowhere"))
                    return
                # otherwise: the player picked a different movable checker

            # pick a checker up
            if kind == "point":
                v = pos.board[idx]
                if v == 0:
                    self.note = "Point %d is empty: tap a %s checker." % (
                        idx + 1, self.me_name())
                    return
                if v < 0:
                    self.note = ("It is %s's move: %s checkers can't be moved. "
                                 "Press Switch turn to hand over."
                                 % (self.me_name(), self.opp_name()))
                    return
            elif kind == "bar":
                if half == "R" or pos.bar_me <= 0:
                    self.note = "There is no %s checker on the bar." % self.me_name()
                    return
            else:
                self.note = "Pick up a checker first, then tap the OFF tray."
                return
            dests = [m for m in moves if m[0] == tapped]
            if not dests:
                if pos.bar_me > 0 and tapped != 24:
                    self.note = "You must enter your checker from the bar first."
                else:
                    self.note = ("That checker has no legal move with the dice "
                                 "left (%s)." % self.dice_left())
                return
            self.sel = (kind, idx, "L")
            self.targets = sorted(self._reach(t, tapped))

        def do_undo(self):
            cancelled = self.cancel_rating()
            if self.busy:                       # a full analysis is running
                return
            if self._cube_undo():               # Double / Take / Pass just done
                self.refresh()
                return
            self.previewing = False
            if self.turn is None or not self.turn.history:
                self.note = "Nothing to undo."
            else:
                self.turn.undo()
                self.pos_base = self.turn.pos
                self.sel, self.targets = None, []
                self.note = "Undid the last move."
            if cancelled:
                self.say("Move again to get a rating, or press ANALYZE.")
            self.pos_view = self.pos_base
            self.refresh()

        def eval_label(self):
            if self.net is None:
                return "Eval: Heuristic"
            return "Eval: Neural" if using_net() else "Eval: Heuristic"

        def do_toggle_eval(self):
            if self.net is None:
                self.say("No net.json found next to backgammon_all.py, so only the "
                         "heuristic evaluator is available. Train one with "
                         "python backgammon_all.py train.")
                return
            set_net(None if using_net() else self.net)
            self.eval_btn.text = self.eval_label()
            self.say("Using the %s evaluator. Press ANALYZE again."
                     % ("neural-network" if using_net() else "heuristic"))

        DOUBLE_TAP = 1.5      # seconds allowed between the two taps

        def _confirmed(self, name, what):
            """Destructive buttons need a quick double tap, so one accidental
            press can't wipe the board. True on the second tap."""
            now = time.time()
            last = getattr(self, "_armed", {}).get(name, -99.0)
            if now - last <= self.DOUBLE_TAP:
                self._armed[name] = -99.0
                return True
            if not hasattr(self, "_armed"):
                self._armed = {}
            self._armed[name] = now
            self.note = "Tap %s again quickly to %s." % (name, what)
            self.refresh()
            return False

        def ask_opening(self, *a):
            if self._confirmed("Opening", "set up the opening position "
                               "(this replaces the current board)"):
                self.do_opening()

        def ask_clear(self, *a):
            if self._confirmed("Clear", "clear the board"):
                self.do_clear()

        def do_opening(self):
            self.pos_base = opening_position()
            self.pos_view, self.previewing = self.pos_base, False
            self.flip, self.last_grade = False, ""
            self.cube_reset()
            self.cancel_rating()
            self.sel, self.targets, self.turn, self.note = None, [], None, ""
            self.say("Opening position loaded.")
            self.refresh()

        def do_clear(self):
            self.cube_reset()
            self.pos_base = Position()
            self.pos_view, self.previewing = self.pos_base, False
            self.cancel_rating()
            self.sel, self.targets, self.turn, self.note = None, [], None, ""
            self.say("Board cleared. Tap points to add checkers (15 each).")
            self.refresh()

        def do_switch(self):
            """Hand the roll to the other player. The board stays exactly as it
            is on screen (colours never change); only the side to move does."""
            if self.busy:
                self.note = "Wait for the analysis to finish, then switch."
                self.refresh()
                return
            if self._offer_pending():
                self.refresh()
                return
            self.cube_hist = []
            t = self.turn
            if t is not None and t.used and not t.finished() \
                    and not self.game_over():
                self.note = ("%s still has dice to play (%s). Finish the move or "
                             "Undo it before switching." % (self.me_name(),
                                                            self.dice_left()))
                self.refresh()
                return
            played = ""
            if self.previewing and self.preview_cand is not None:
                # a line from the analysis is on the board: Switch turn plays it
                c = self.preview_cand
                self.pos_base = c.pos.copy()
                played = "%s played %s. " % (self.me_name(),
                                             c.notation or "(no move)")
                self.previewing = False
            pos = self._begin_edit()
            if self.game_over(pos):          # nobody rolls after the last checker
                self.pos_view, self.preview_cand = self.pos_base, None
                self.turn, self.sel, self.targets, self.note = None, None, [], ""
                self.say("%s%s" % (played, self.result_text(pos)))
                self.refresh()
                return
            self.pos_base = pos.flipped()
            self.pos_view = self.pos_base
            self.preview_cand = None
            self.flip = not self.flip
            self.sel, self.targets, self.turn, self.note = None, [], None, ""
            self.cands = []
            for row in self.dice.values():          # next player rolls afresh
                for tb in row.children:
                    if isinstance(tb, ToggleButton):
                        tb.state = "normal"
            self.sel, self.targets, self.turn, self.note = None, [], None, ""
            if self.t_move.state != "down":
                self.t_move.state = "down"
            last = ("\nLast play: %s" % self.last_grade) if self.last_grade else ""
            self.say("%s%s to roll. Pick the dice, then ANALYZE or move the "
                     "checkers yourself.%s" % (played, self.me_name(), last))
            self.refresh()

        do_swap = do_switch              # old name

        def do_reset_view(self):
            self.previewing = False
            self.sel = None
            self.pos_view = self.pos_base
            self.refresh()

        # ---- analysis -------------------------------------------------------
        def do_analyze(self):
            if self.busy:
                return
            if self.turn is not None and self.turn.used:
                self.say("The analysis is for the position BEFORE you move. "
                         "Press Undo until the board is back at the start.")
                return
            pos = self._begin_edit().copy()
            if self.game_over(pos):
                self.say(self.result_text(pos))
                return
            if self.cube_offer is not None:
                self._offer_pending()
                self.say(self.note)
                return
            d1, d2 = self.die("d1"), self.die("d2")
            if d1 is None or d2 is None:
                self.say("Pick both dice first.")
                return
            probs = validate(pos)
            if probs:
                self.say("Fix the board first:\n" + "; ".join(probs))
                return
            self.busy = True
            self.go.text = "Thinking..."
            self.go.disabled = True
            self.say("Evaluating every legal play against all 21 opposing rolls...")

            def work():
                try:
                    c = analyze(pos, d1, d2, depth=2, top_n=8)
                    err = None
                except Exception as e:           # keep the UI alive
                    c, err = [], repr(e)
                Clock.schedule_once(lambda dt: self.show(c, d1, d2, err))

            threading.Thread(target=work, daemon=True).start()

        def rate_turn(self):
            """Grade the finished manual turn against the engine (background)."""
            t = self.turn
            start, final = t.start.copy(), t.pos.copy()
            d1, d2, used = t.dice[0], t.dice[1], t.used
            token = object()
            self.rating_token = token
            self.busy = True
            self.go.text = "Rating..."
            self.go.disabled = True
            self.note = ""
            self.say("Turn complete: %s. Rating your play against the engine..."
                     % (t.notation() or "-"))

            def work():
                try:
                    r, err = rate_play(start, d1, d2, final), None
                    if r is None:
                        err = "could not match your play to a legal play"
                except Exception as e:           # keep the UI alive
                    r, err = None, repr(e)
                Clock.schedule_once(
                    lambda dt: self.show_rating(token, t, used, r, d1, d2, err))

            threading.Thread(target=work, daemon=True).start()

        def cancel_rating(self):
            """Drop a rating that is still being computed (its result is ignored)."""
            if self.rating_token is None:
                return False
            self.rating_token = None
            self.busy = False
            self.go.text = "ANALYZE"
            self.go.disabled = False
            return True

        def show_rating(self, token, turn, used, rating, d1, d2, err):
            if token is not self.rating_token:       # cancelled: ignore silently
                return
            self.rating_token = None
            if self.turn is not turn or turn.used != used:      # defensive
                self.busy = False
                self.go.text = "ANALYZE"
                self.go.disabled = False
                self.say("Move again to get a rating, or press ANALYZE.")
                return
            if err:
                self.busy = False
                self.go.text = "ANALYZE"
                self.go.disabled = False
                self.say("Could not rate your play: " + err)
                return
            self.show(rating["cands"], d1, d2, None, rating=rating)

        def show(self, cands, d1, d2, err, rating=None):
            self.busy = False
            self.go.text = "ANALYZE"
            self.go.disabled = False
            self.cands = cands
            self.results.clear_widgets()
            if err:
                self.say("Error: " + err)
                return
            if not cands:
                self.say("No legal move with %d-%d: you must pass." % (d1, d2))
                return
            best = cands[0]
            if rating is not None:
                headline, detail = rating_text(rating)
                self.last_grade = "%s %s" % (self.me_name(), headline[0].lower()
                                             + headline[1:])
                colour = {"Best move": "7dff9a", "Essentially equal": "7dff9a",
                          "Good": "c8f08a", "Inaccuracy": "ffd36b",
                          "Mistake": "ff9a5c", "Blunder": "ff6b6b"}.get(
                    detail.split(":")[0], "ffffff")
                text = ("[b]%s[/b]\n[color=%s]%s[/color]\nBest: %s (%s for %s). "
                        "Your row is orange; tap any line to preview it."
                        % (headline, colour, detail, best.notation or "(no move)",
                           score_text(best), self.me_name()))
                hh = dp(100)
            else:
                text = ("[b]Best for %s: %s[/b]   (%s)\n"
                        "Tap a line to preview the resulting position."
                        % (self.me_name(), best.notation or "(no move)",
                           score_text(best)))
                hh = dp(64)
            head = Label(
                text=text,
                markup=True, size_hint_y=None, height=hh, font_size=sp(15),
                halign="center", valign="middle")
            head.bind(size=lambda w, s: setattr(w, "text_size", s))
            self.results.add_widget(head)
            for i, c in enumerate(cands[:25], 1):
                shot = ("%d/36 shots" % c.shot_rolls) if c.blots else "safe"
                gap = "" if i == 1 else "  (%s)" % gap_text(cands[0], c)
                mine = rating is not None and c is rating["mine"]
                btn = Button(
                    text="%d.  %s%s\n[size=%d]%s%s   |   %s   |   %d blot%s%s"
                         "   |   %s[/size]"
                         % (i, c.notation or "(no move)",
                            "   [b]<- YOUR PLAY[/b]" if mine else "",
                            int(sp(12)),
                            score_text(c), gap, shot, c.blots,
                            "" if c.blots == 1 else "s",
                            ("   |   " + dance_text(c)) if c.dance is not None
                            else "",
                            "2-ply" if c.ply == 2 else "1-ply"),
                    markup=True, size_hint_y=None, height=dp(66),
                    halign="left", valign="middle", font_size=sp(17),
                    background_color=(0.62, 0.38, 0.1, 1) if mine
                    else (0.2, 0.34, 0.5, 1) if i == 1
                    else (0.18, 0.2, 0.24, 1))
                btn.bind(size=lambda w, s: setattr(w, "text_size",
                                                   (s[0] - dp(12), s[1])))
                btn.bind(on_release=lambda _b, cc=c: self.preview_and_close(cc))
                self.results.add_widget(btn)
            self.note = ""                # nothing may hide the verdict
            if rating is not None:        # keep the grade on the board screen too
                self.message = "[b]%s[/b]  %s  (Moves button: full list)" % (
                    headline, detail)
            else:
                self.message = ""
            self.refresh()
            self.open_results()           # both an analysis and a grade open it

        def preview(self, cand):
            self.preview_cand = cand
            self.previewing = True
            self.pos_view = cand.pos
            self.refresh()

    BGApp().run()


# ==========================================================================
# 7. CONSOLE ANALYZER, TEST RUNNER, COMMAND LINE
# ==========================================================================

def _parse_points(text, sign):
    """'24:2,13:5' -> {index: signed count}. Point numbers are the same
    numbers shown on the app's board (1..24, your home board is 1-6)."""
    out = {}
    for part in filter(None, (p.strip() for p in text.split(","))):
        pt, n = part.split(":")
        pt, n = int(pt), int(n)
        if not 1 <= pt <= 24 or n < 1:
            raise ValueError("bad point spec %r" % part)
        out[pt - 1] = out.get(pt - 1, 0) + sign * n
    return out


def analyze_main():
    ap = argparse.ArgumentParser(
        description="Console analyzer (no Kivy needed). With no position "
                    "options it analyses the OPENING position.")
    ap.add_argument("d1", type=int, nargs="?", default=3)
    ap.add_argument("d2", type=int, nargs="?", default=1)
    ap.add_argument("--eval", choices=["net", "heuristic"], default="net")
    ap.add_argument("--net", default=NETFILE, help="path to net.json")
    ap.add_argument("--depth", type=int, default=2, choices=[1, 2])
    ap.add_argument("--light", default="",
                    help='your checkers, e.g. "24:2,13:5,8:3,6:5"')
    ap.add_argument("--red", default="",
                    help='opponent checkers, e.g. "1:2,12:5,17:3,19:5"')
    ap.add_argument("--bar-light", type=int, default=0)
    ap.add_argument("--bar-red", type=int, default=0)
    ap.add_argument("--off-light", type=int, default=0)
    ap.add_argument("--off-red", type=int, default=0)
    a = ap.parse_args()
    if not (1 <= a.d1 <= 6 and 1 <= a.d2 <= 6):
        sys.exit("Dice must be 1-6.")
    set_net(None)
    if a.eval == "net":
        if os.path.exists(a.net):
            set_net(load(a.net))
        else:
            print("(no net file at %s: using the heuristic evaluator)" % a.net)
    if a.light or a.red or a.bar_light or a.bar_red or a.off_light \
            or a.off_red:
        pos = Position(bar_me=a.bar_light, bar_opp=a.bar_red,
                       off_me=a.off_light, off_opp=a.off_red)
        for i, v in _parse_points(a.light, 1).items():
            pos.board[i] += v
        for i, v in _parse_points(a.red, -1).items():
            if pos.board[i] > 0:
                sys.exit("Point %d holds both colours." % (i + 1))
            pos.board[i] += v
        problems = validate(pos)
        if problems:
            sys.exit("Fix the position: " + "; ".join(problems))
    else:
        pos = opening_position()
    me, opp = pip_counts(pos)
    nh, _, _ = hit_stats(pos)
    print("Evaluator: %s | roll %d-%d | pips: you %d, opponent %d | "
          "opponent hits a blot now on %d/36 rolls"
          % ("neural network" if using_net() else "heuristic",
             a.d1, a.d2, me, opp, nh))
    t0 = time.time()
    cands = analyze(pos, a.d1, a.d2, depth=a.depth)
    if not cands:
        print("No legal move: you must pass.")
        return
    print("%-3s %-26s %-16s %-10s %s" % ("#", "play", "score", "shots", "blots"))
    for i, c in enumerate(cands[:10], 1):
        shot = ("%d/36" % c.shot_rolls) if c.blots else "safe"
        print("%-3d %-26s %-16s %-10s %d  (%s)%s" % (
            i, c.notation or "(none)", score_text(c), shot, c.blots,
            "2-ply" if c.ply == 2 else "1-ply",
            ("  " + dance_text(c)) if c.dance is not None else ""))
    print("(%d legal plays, %.2fs)" % (len(cands), time.time() - t0))


def run_tests():
    set_net(None)
    print("--- rules, odds, forced moves ---")
    test_shot_table()
    test_forced_rules()
    test_opening_roll_count()
    test_fast_vs_bruteforce()
    test_opening_book(1)
    test_opening_book(2)
    test_editing()
    test_refusals()
    test_turn_specific_rules()
    test_turn_matches_generator()
    test_dance()
    test_rate_play()
    test_smoke_midgame()
    if np is None:
        print("\nNumPy not installed: skipped the network tests "
              "(pip install numpy).")
        return
    print("--- neural network ---")
    test_probs_flip_is_involution()
    test_terminal_points()
    test_numpy_matches_pure_python()
    test_lambda_returns_and_game()
    test_learning_signal()
    test_engine_hook_and_export()
    print("\nAll tests finished.")


USAGE = """\
backgammon_all.py -- one file, several modes

  python backgammon_all.py app                    touch app (needs kivy)
  python backgammon_all.py analyze 3 1            rank moves, opening position
  python backgammon_all.py analyze 6 4 --light "24:2,13:5,8:3,6:5" \\
         --red "1:2,12:5,17:3,19:5"               your own position
  python backgammon_all.py arena --games 400      net vs heuristic (net.json)
  python backgammon_all.py arena --b random       net vs random mover
  python backgammon_all.py train                  self-play training (numpy)
  python backgammon_all.py train --resume net.npz --lr 2e-4
  python backgammon_all.py test                   run all self-tests

Keep net.json next to this file. Add --help after a mode for its options.
"""


def cli():
    mode = sys.argv[1] if len(sys.argv) > 1 else "app"
    sys.argv = [sys.argv[0]] + sys.argv[2:]
    if mode == "app":
        try:
            run_app()
        except ImportError as e:
            if "kivy" not in str(e).lower():
                raise
            print("The touch app needs Kivy:  pip install kivy\n")
            print(USAGE)
    elif mode == "analyze":
        analyze_main()
    elif mode == "arena":
        arena_main()
    elif mode == "train":
        train_main()
    elif mode == "test":
        run_tests()
    else:
        print(USAGE)


if __name__ == "__main__":
    mp.freeze_support()
    cli()
