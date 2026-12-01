"""The formal program that a construct-event-network task asks the solver to implement, and its interpreter.

A program is a list of signal definitions over steps t = 0, 1, 2, ...; every signal is 0 or 1.
  ("counter", name, m, a)            x(t) = (a + t) mod m
  ("max", name, counter)             1 when x(t) = m - 1
  ("zero", name, counter)            1 when x(t) = 0
  ("and", name, A, B)                A(t-1) * B(t-1) for t >= 1; 0 at t = 0
  ("delay", name, A)                 A(t-1) for t >= 1; 0 at t = 0
  ("wrap", name, gate, m, r)         n(t) = r + number of steps s < t with gate(s) = 1;
                                     1 when t >= 1, gate(t-1) = 1 and n(t) is a multiple of m
Outputs: y_j(t) = c_j + a_j * S_j(t).
The interpreter below is the definition of the required behavior (it does not use any network).
"""
import numpy as np


def interpret(program, outputs, steps):
    """Returns y[0..steps] as an array [steps+1, len(outputs)]."""
    t = np.arange(steps + 1)
    sig, counters = {}, {}
    for line in program:
        kind, name = line[0], line[1]
        if kind == "counter":
            counters[name] = ((line[3] + t) % line[2], line[2])
        elif kind == "max":
            x, m = counters[line[2]]
            sig[name] = (x == m - 1).astype(np.int64)
        elif kind == "zero":
            x, m = counters[line[2]]
            sig[name] = (x == 0).astype(np.int64)
        elif kind == "and":
            s = np.zeros(steps + 1, dtype=np.int64)
            s[1:] = sig[line[2]][:-1] * sig[line[3]][:-1]
            sig[name] = s
        elif kind == "delay":
            s = np.zeros(steps + 1, dtype=np.int64)
            s[1:] = sig[line[2]][:-1]
            sig[name] = s
        elif kind == "wrap":
            g, m, r = sig[line[2]], line[3], line[4]
            n = r + np.concatenate([[0], np.cumsum(g)[:-1]])      # n(t) = r + firings before t
            s = np.zeros(steps + 1, dtype=np.int64)
            s[1:] = g[:-1] * (n[1:] % m == 0)
            sig[name] = s
        else:
            raise ValueError(kind)
    return np.stack([c + a * sig[name] for name, a, c in outputs], axis=1).astype(np.float64)


def describe(program, outputs):
    """The program as text for the task statement."""
    lines = []
    for line in program:
        kind, name = line[0], line[1]
        if kind == "counter":
            lines.append("%s: counter, x_%s(t) = (%d + t) mod %d" % (name, name, line[3], line[2]))
        elif kind == "max":
            lines.append("%s(t) = 1 if x_%s(t) = its modulus minus 1, else 0" % (name, line[2]))
        elif kind == "zero":
            lines.append("%s(t) = 1 if x_%s(t) = 0, else 0" % (name, line[2]))
        elif kind == "and":
            lines.append("%s(t) = %s(t-1) * %s(t-1) for t >= 1; %s(0) = 0" % (name, line[2], line[3], name))
        elif kind == "delay":
            lines.append("%s(t) = %s(t-1) for t >= 1; %s(0) = 0" % (name, line[2], name))
        elif kind == "wrap":
            lines.append("%s(t) = 1 if t >= 1 and %s(t-1) = 1 and n_%s(t) is a multiple of %d, else 0, where n_%s(t) = %d + "
                         "the number of steps s < t with %s(s) = 1" % (name, line[2], name, line[3], name, line[4], line[2]))
    outs = ["y_%d(t) = %g + %g * %s(t)" % (j, c, a, name) for j, (name, a, c) in enumerate(outputs)]
    return "; ".join(lines) + ". OUTPUTS: " + "; ".join(outs) + "."
