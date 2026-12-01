# WHY: CLOCK-DESIGN — construct weights from symbolic modular-clock identities
# and Chinese-remainder phase composition; no trajectory is evaluated.
import numpy as np
from sympy.ntheory.modular import crt

d = np.load("/work/live_normalization.npz")
A, B, C, x0 = d["A"], d["B"], d["C"], d["x0"]
names = d["names"].tolist()
ix = {name: i for i, name in enumerate(names)}

def initial(name):
    value = x0[ix[name]]
    assert value == int(value)
    return int(value)

def reset_modulus(counter, pulse):
    value = -A[ix[counter], ix[pulse]]
    assert value == int(value)
    return int(value)

def compose(moduli, residues):
    result = crt(moduli, residues, check=True)
    assert result is not None
    residue, period = map(int, result)
    return period, residue

ma = reset_modulus("qa", "pa")
mb = reset_modulus("qb", "pb")
mc = reset_modulus("qc", "pc")
md = reset_modulus("qd", "pd")
me = reset_modulus("qe", "pe")

# Clock invariant: q is an integer residue, p indicates q == modulus-1.
# ra indicates the qa wrap. u is the one-step-delayed AND of ra and pb.
Pu, ru = compose([ma, mb],
                 [(1 - initial("qa")) % ma, (-initial("qb")) % mb])

# An event counter with reset modulus m and initial count q emits on
# input number m-q, delayed one step. Separated inputs make its output
# periodic with m times the input period.
assert all(initial(name) == 0 for name in
           ["pa", "ra", "pb", "pc", "u", "pd", "pe", "v"])
assert 0 < initial("qa") < ma - 1
assert 0 <= initial("qb") < mb - 1
assert 0 <= initial("qc") < mc - 1
assert 0 <= initial("qd") < md
assert 0 <= initial("qe") < me
assert Pu > 1

Pd = md * Pu
rd = ru + (md - initial("qd") - 1) * Pu + 1
Pe = me * Pd
re = rd + (me - initial("qe") - 1) * Pd + 1
assert 0 < rd < Pd and 0 < re < Pe

# v is the one-step-delayed AND of pe and pc.
Pv, rv = compose([Pe, mc],
                 [(re + 1) % Pe, (-initial("qc")) % mc])

periods = [Pu, Pe, Pd, Pv]
residues = [ru, re, rd, rv]
channels = ["u", "pe", "pd", "v"]

Wt = np.zeros((8, 8), dtype=np.float64)
bt = np.zeros(8, dtype=np.float64)
Vt = np.zeros((4, 8), dtype=np.float64)
ht = np.zeros(8, dtype=np.float64)

for j, (period, residue, channel) in enumerate(zip(periods, residues, channels)):
    assert 0 < residue < period
    q, p = 2*j, 2*j + 1
    # q' = relu(q - period*p + 1)
    # p' = relu(q - period*p + 2 - period)
    Wt[q, q] = Wt[p, q] = 1
    Wt[q, p] = Wt[p, p] = -period
    bt[q], bt[p] = 1, 2 - period
    ht[q] = period - 1 - residue
    Vt[j, p] = C[j, ix[channel]]
    assert np.count_nonzero(C[j]) == 1

answer = dict(W=Wt, b=bt, V=Vt, c=d["c"].copy(), h0=ht)
for value in answer.values():
    assert value.dtype == np.float64
    assert np.all(np.isfinite(value))
    assert np.max(np.abs(value)) <= 1e12
np.savez("/work/answer.npz", **answer)

np.save("/work/source_initial.npy", W["h0"][None, :].copy())
target_input = np.zeros((1, 20), dtype=np.float64)
target_input[0, :8] = ht
np.save("/work/target_initial.npy", target_input)

print("Output periods:", periods)
print("Output phase residues:", residues)
print("Target h0:", ht)
print("Target W:\n", Wt)
print("Target b:", bt)
print("Target V:\n", Vt)
print("Target c:", answer["c"])
