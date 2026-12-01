"""Shared arithmetic of the event-network operation tasks (compress, re-clock, merge).

An event is (period P, phase f): the unit is 1 at the steps t = f (mod P) and 0 otherwise; None means it never fires.
An output is  y[t] = c + sum_k amp_k * event_k[t].
"""
import math

import numpy as np

T_SHOW = 1024      # steps returned by one execution
TOL = 1e-6
N_OUT = 4


def subsample(event, rate):
    """The event seen every `rate` steps: it is 1 at t' when rate * t' = f (mod P)."""
    if event is None or rate == 1:
        return event
    P, f = event
    g = math.gcd(rate, P)
    if f % g:
        return None
    Pn = P // g
    if Pn == 1:
        return (1, 0)
    return (Pn, (f // g) * pow(rate // g, -1, Pn) % Pn)


def wanted(outputs, steps, rate=1):
    """y[0..steps] for outputs = [(c, [(amp, P, f) or (amp, None, None), ...]), ...] read every `rate` steps."""
    t = np.arange(steps + 1, dtype=np.int64)
    ys = np.empty((steps + 1, len(outputs)))
    for j, (c, terms) in enumerate(outputs):
        y = np.full(steps + 1, float(c))
        for amp, P, f in terms:
            ev = subsample(None if P is None else (int(P), int(f)), rate)
            if ev is not None:
                y += float(amp) * ((t % ev[0]) == ev[1])
        ys[:, j] = y
    return ys


def distinct_events(outputs, rate=1):
    """Distinct firing events after re-clocking, in order of first use."""
    seen = []
    for _, terms in outputs:
        for _, P, f in terms:
            ev = subsample(None if P is None else (int(P), int(f)), rate)
            if ev is not None and ev not in seen:
                seen.append(ev)
    return seen


def counter_network(outputs, width, rate=1):
    """One two-unit counter per distinct firing event; outputs are sums of their wrap units.
    v' = relu(v + 1 - P u), u' = relu(v - P u - (P - 3)); u is 1 exactly at t = f (mod P)."""
    events = [e for e in distinct_events(outputs, rate) if e[0] != 1]     # a period-1 event is a constant
    if any(P < 5 for P, _ in events):
        raise ValueError("an event period is below 5; a two-unit counter cannot hold it")
    if 2 * len(events) > width:
        raise ValueError("needs %d units, width is %d" % (2 * len(events), width))
    W, b, h0 = np.zeros((width, width)), np.zeros(width), np.zeros(width)
    V, c = np.zeros((len(outputs), width)), np.zeros(len(outputs))
    for k, (P, f) in enumerate(events):
        v, u = 2 * k, 2 * k + 1
        x0 = (P - 1 - f) % P
        W[v, v], W[v, u], b[v] = 1, -P, 1
        W[u, v], W[u, u], b[u] = 1, -P, -(P - 3)
        h0[v], h0[u] = x0, float(x0 == P - 1)
    for j, (c0, terms) in enumerate(outputs):
        c[j] = c0
        for amp, P, f in terms:
            ev = subsample(None if P is None else (int(P), int(f)), rate)
            if ev is None:
                continue
            if ev[0] == 1:
                c[j] += amp
            else:
                V[j, 2 * events.index(ev) + 1] += amp
    return {"W": W, "b": b, "V": V, "c": c, "h0": h0}


def run(W, b, V, c, h0, steps):
    h = np.asarray(h0, dtype=np.float64)
    ys = np.empty((steps + 1, V.shape[0]))
    ys[0] = V @ h + c
    for t in range(steps):
        h = np.maximum(W @ h + b, 0.0)
        ys[t + 1] = V @ h + c
    return ys
