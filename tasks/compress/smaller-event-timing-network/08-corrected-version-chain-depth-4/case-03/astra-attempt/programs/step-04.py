# WHY: Normalize source weights, derive event periods/phases from counter identities,
# and construct four independent two-unit clocks without running any network.
import numpy as np
import json
from sympy.ntheory.modular import solve_congruence

src = W
names = ["a", "ap", "ar", "b", "bp", "gate",
         "r", "p", "d", "s", "q", "e", "u", "v", "f", "w", "z"]
ids = [9, 2, 18, 4, 10, 8, 14, 0, 23, 19, 21, 5, 24, 16, 13, 3, 12]
scales = np.array([2,32,1/8,1,16,1/32,1/32,1/16,2,
                   1/2,32,16,32,1,4,1/32,1/2], dtype=np.float64)
A = scales[:,None] * src["W"][np.ix_(ids, ids)] / scales[None,:]
B = scales * src["b"][ids]
H = scales * src["h0"][ids]
O = src["V"][:,ids] / scales[None,:]
ix = {name:i for i,name in enumerate(names)}

# Check that the selected subsystem contains every ancestor of the outputs.
outside = sorted(set(range(25)) - set(ids))
assert not np.any(src["W"][np.ix_(ids, outside)])
assert not np.any(src["V"][:,outside])

for i, name in enumerate(names):
    terms = " ".join(f"{A[i,j]:+g}*{names[j]}" for j in np.flatnonzero(A[i]))
    print(f"{name}' = R({terms} {B[i]:+g}); supplied initial={H[i]:g}")
print("Normalized output weights:\n", O)

def expect(row, terms, bias):
    expected = np.zeros(len(names))
    for name, value in terms.items():
        expected[ix[name]] = value
    assert np.array_equal(A[ix[row]], expected)
    assert B[ix[row]] == bias

def clock(x, p):
    P = int(-A[ix[x],ix[p]])
    expect(x, {x:1, p:-P}, 1)
    expect(p, {x:1, p:-P}, 3-P)
    assert H[ix[p]] == 0 and 0 <= H[ix[x]] <= P-2
    return P, int(H[ix[x]])

Pa, a0 = clock("a", "ap")
Pb, b0 = clock("b", "bp")
expect("ar", {"ap":Pa, "a":-1}, 0)
expect("gate", {"bp":1, "ar":1}, -1)
assert H[ix["ar"]] == H[ix["gate"]] == 0

# Integer congruences for the coincidence, followed by its one-step delay.
common, base_period = solve_congruence(
    ((-a0) % Pa, Pa), ((Pb-1-b0) % Pb, Pb))
base_period, base_phase = int(base_period), int(common)+1
assert 0 < base_phase < base_period

def divider(x, p, drive, period, phase):
    K = int(-A[ix[x],ix[p]])
    expect(x, {x:1, p:-K, drive:1}, 0)
    expect(p, {x:1, p:-K, drive:1}, 1-K)
    initial_count = int(H[ix[x]])
    assert 0 <= initial_count < K and H[ix[p]] == 0
    result = (K*period, phase + 1 + (K-initial_count-1)*period)
    assert 0 < result[1] < result[0]
    return result

def delay(dst, source, period, phase):
    expect(dst, {source:1}, 0)
    assert H[ix[dst]] == 0
    assert phase+1 < period
    return period, phase+1

Pp, Fp = divider("r", "p", "gate", base_period, base_phase)
Pd, Fd = delay("d", "p", Pp, Fp)
Pq, Fq = divider("s", "q", "d", Pd, Fd)
Pe, Fe = delay("e", "q", Pq, Fq)
Pv, Fv = divider("u", "v", "e", Pe, Fe)
Pf, Ff = delay("f", "v", Pv, Fv)
Pz, Fz = divider("w", "z", "f", Pf, Ff)

out_names = ["d", "p", "f", "z"]
periods = [Pd, Pp, Pf, Pz]
phases = [Fd, Fp, Ff, Fz]
amplitudes = [O[j,ix[name]] for j,name in enumerate(out_names)]
for j, name in enumerate(out_names):
    assert np.count_nonzero(O[j]) == 1

target = dict(W=np.zeros((8,8)), b=np.zeros(8),
              V=np.zeros((4,8)), c=src["c"].copy(), h0=np.zeros(8))
for j, (P, phase, amplitude) in enumerate(zip(periods, phases, amplitudes)):
    x, p = 2*j, 2*j+1
    target["W"][x,x] = target["W"][p,x] = 1
    target["W"][x,p] = target["W"][p,p] = -P
    target["b"][x] = 1
    target["b"][p] = 3-P
    target["h0"][x] = P-1-phase
    target["V"][j,p] = amplitude

assert all(a.dtype == np.float64 for a in target.values())
assert max(np.max(np.abs(a)) for a in target.values()) <= 1e12
np.savez("/work/answer.npz", **target)

metadata = dict(periods=periods, phases=phases,
                amplitudes=[float(a) for a in amplitudes],
                base_period=base_period, base_phase=base_phase)
with open("/work/design.json", "w") as f:
    json.dump(metadata, f, indent=2)
np.save("/work/source_h0.npy", src["h0"][None,:])
padded = np.zeros((1,25))
padded[0,:8] = target["h0"]
np.save("/work/candidate_h0.npy", padded)
print("Derived design:", metadata)
print("Target initial state:", target["h0"])
print("Wrote /work/answer.npz")
