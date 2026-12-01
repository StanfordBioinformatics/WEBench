"""Family: read-event-periods (design T04, protocol v5.4, category Read, boundary axis: coupling).

A hand-built, autonomous, tied ReLU recurrent network

    h[t+1] = relu(W h[t] + b),   y[t] = V h[t] + c,   h[0] = h0

holds interacting counters. Each of its 4 outputs is eventually periodic. The
task is to give the exact eventual period of each output. Periods are far
longer than anything that can be run.

Building blocks, in normalised integer coordinates (the public network is the
same system after a permutation of the units and a power-of-two rescaling of
each unit, both of which leave a ReLU network's function unchanged and are
exact in float64):

  free counter, modulus m, start x0:
      v' = relu(v + 1 - m u)            v = x, runs 0..m-1
      u' = relu(v - m u - (m - 3))      u = [x == m-1]
      z' = relu(m u - v)                z = [x == 0]          (optional)
  AND of two event units a, b (one step late):
      A' = relu(a + b - 1)
  delay of an event unit a:
      d' = relu(a)
  gated counter, modulus m, gate unit g, start v0:
      v' = relu(v + g - m e)            counts gate firings; shows m for one step, then restarts
      e' = relu(v + g - m e - (m - 1))  e = [v == m]: fires once per m gate firings

An *event* is a unit that is 1 at times t = phase (mod period) and 0
otherwise, or never 1. Every unit used as a gate or as an output is an event
with exactly one firing per period, so its minimal period is known exactly:

  u of a free counter      (m, m-1-x0)
  z of a free counter      (m, -x0)
  AND(a, b)                (lcm(Pa, Pb), tau+1) where tau solves the two congruences, or never
  e of a gated counter     (m * Pg, s1 + (m - v(S) - 1) * Pg + 1), or never if its gate never fires

The coupling level is the depth of gated counters stacked on each other.
"""
import math

import numpy as np

T_RUN = 1024        # steps returned by one execution
QUIET = 16          # no event fires before this step
N_OUT = 4
N_DIGITS = 24


# --------------------------------------------------------------------------- abstract system
class System:
    """Units in normalised integer coordinates. Each unit: next = relu(sum_j w[j] * unit_j + bias)."""

    def __init__(self):
        self.rows = []      # (dict {unit: weight}, bias)
        self.init = []
        self.event = {}     # unit -> ("free", m, phase) | ("and", a, b) | ("gated", m, gate, v_unit)
        self.label = []

    def _add(self, weights, bias, init, label):
        self.rows.append((dict(weights), bias))
        self.init.append(init)
        self.label.append(label)
        return len(self.rows) - 1

    def free_counter(self, m, x0, with_zero=True):
        assert m >= 5 and 0 <= x0 < m
        v = self._add({}, 1, x0, "v")
        u = self._add({}, -(m - 3), int(x0 == m - 1), "u")
        self.rows[v][0].update({v: 1, u: -m})
        self.rows[u][0].update({v: 1, u: -m})
        self.event[u] = ("free", m, (m - 1 - x0) % m)
        out = {"v": v, "max": u}
        if with_zero:
            z = self._add({u: m, v: -1}, 0, int(x0 == 0), "z")
            self.event[z] = ("free", m, (-x0) % m)
            out["zero"] = z
        return out

    def and_unit(self, a, b):
        A = self._add({a: 1, b: 1}, -1, 0, "and")
        self.event[A] = ("and", a, b)
        return A

    def delay_unit(self, a):
        d = self._add({a: 1}, 0, 0, "delay")
        self.event[d] = ("delay", a)
        return d

    def gated_counter(self, m, gate, v0):
        assert m >= 5 and 0 <= v0 < m
        v = self._add({}, 0, v0, "gv")
        e = self._add({}, -(m - 1), 0, "ge")
        self.rows[v][0].update({v: 1, gate: 1, e: -m})
        self.rows[e][0].update({v: 1, gate: 1, e: -m})
        self.event[e] = ("gated", m, gate, v)
        return {"v": v, "wrap": e}

    # ---- exact integer simulation of the normalised system
    def simulate(self, steps, start=None):
        n = len(self.rows)
        Wn = np.zeros((n, n), dtype=np.int64)
        bn = np.zeros(n, dtype=np.int64)
        for i, (w, bias) in enumerate(self.rows):
            for j, val in w.items():
                Wn[i, j] = val
            bn[i] = bias
        h = np.array(self.init if start is None else start, dtype=np.int64)
        traj = np.empty((steps + 1, n), dtype=np.int64)
        traj[0] = h
        for t in range(steps):
            h = np.maximum(Wn @ h + bn, 0)
            traj[t + 1] = h
        return traj

    # ---- the event calculus: (period, phase), or None for "never fires"
    def events(self):
        """Exact (period, phase) of every event unit: the unit is 1 at t = phase (mod period), else 0.

        Uses weights and the initial state only; nothing is simulated. It relies on the family's
        "quiet start": no event fires before step QUIET, so a gated counter still holds its
        initial value when its gate's first firing arrives (the generator enforces and tests this).
        """
        out = {}

        def solve(unit):
            if unit in out:
                return out[unit]
            kind = self.event[unit]
            if kind[0] == "free":
                res = (kind[1], kind[2])
            elif kind[0] == "delay":
                ea = solve(kind[1])
                res = None if ea is None else (ea[0], (ea[1] + 1) % ea[0])
            elif kind[0] == "and":
                ea, eb = solve(kind[1]), solve(kind[2])
                if ea is None or eb is None:
                    res = None
                else:
                    (Pa, fa), (Pb, fb) = ea, eb
                    g = math.gcd(Pa, Pb)
                    if (fa - fb) % g != 0:
                        res = None          # the two events never coincide
                    else:
                        L = Pa // g * Pb
                        q = Pb // g
                        k = ((fb - fa) // g * pow(Pa // g, -1, q)) % q if q > 1 else 0
                        tau = (fa + Pa * k) % L      # the step at which both inputs are 1
                        res = (L, (tau + 1) % L)     # the AND unit is one step late
            else:
                _, m, gate, v = kind
                eg = solve(gate)
                if eg is None:
                    res = None
                else:
                    Pg, fg = eg
                    v0 = self.init[v]
                    # the (m - v0)-th gate firing brings the counter to m; the wrap unit shows it one step later
                    res = (m * Pg, (fg + (m - v0 - 1) * Pg + 1) % (m * Pg))
            out[unit] = res
            return res

        for unit in self.event:
            solve(unit)
        return out

    def check_against_simulation(self, steps):
        """Generator-side test: the calculus must match an exact simulation on the first `steps` steps."""
        traj = self.simulate(steps)
        t = np.arange(steps + 1)
        for unit, res in self.events().items():
            want = np.zeros(steps + 1, dtype=np.int64) if res is None else (t % res[0] == res[1]).astype(np.int64)
            if not np.array_equal(traj[:, unit], want):
                bad = int(np.argmax(traj[:, unit] != want))
                raise AssertionError("event calculus differs from simulation: unit %d (%s) at step %d" % (unit, self.label[unit], bad))
        return True


def gauge(system, rng, max_shift=5):
    """Permute the units and rescale each by a power of two. Exact in float64; the function is unchanged."""
    n = len(system.rows)
    perm = rng.permutation(n)           # new index i holds old unit perm[i]
    inv = np.argsort(perm)
    scale = 2.0 ** rng.integers(-max_shift, max_shift + 1, size=n)   # for old units
    W = np.zeros((n, n))
    b = np.zeros(n)
    for old_i, (w, bias) in enumerate(system.rows):
        for old_j, val in w.items():
            W[inv[old_i], inv[old_j]] = val * scale[old_i] / scale[old_j]
        b[inv[old_i]] = bias * scale[old_i]
    h0 = np.zeros(n)
    for old_i, val in enumerate(system.init):
        h0[inv[old_i]] = val * scale[old_i]
    return W, b, h0, inv, scale


def run_network(W, b, V, c, h0, steps=T_RUN):
    """Outputs y[0..steps] of the public network from the state h0 (float64, exact for this family)."""
    h = np.asarray(h0, dtype=np.float64)
    ys = np.empty((steps + 1, V.shape[0]))
    ys[0] = V @ h + c
    for t in range(steps):
        h = np.maximum(W @ h + b, 0.0)
        ys[t + 1] = V @ h + c
    return ys


def digits_of(value, width=N_DIGITS):
    s = str(int(value))
    assert len(s) <= width
    return [0] * (width - len(s)) + [int(ch) for ch in s]


def from_digits(row):
    return int("".join(str(int(d)) for d in row))


def is_minimal_period(seq, period, t0=0):
    """True when `period` is the minimal period of seq[t0:] (tests on small moduli).
    seq must cover at least two periods. A smaller period would divide `period`, so it is enough
    to test period / q for every prime q dividing it."""
    seq = np.asarray(seq)[t0:]
    if len(seq) < 2 * period:
        raise ValueError("sequence too short")
    if not np.array_equal(seq[period:], seq[:-period]):
        return False
    n, q = period, 2
    primes = set()
    while q * q <= n:
        while n % q == 0:
            primes.add(q)
            n //= q
        q += 1
    if n > 1:
        primes.add(n)
    for q in primes:
        d = period // q
        if np.array_equal(seq[d:], seq[:-d]):
            return False
    return True
