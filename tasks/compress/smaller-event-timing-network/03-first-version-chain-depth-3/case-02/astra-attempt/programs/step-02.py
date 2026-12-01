# WHY: Normalize the source by a positive diagonal transformation, derive event-clock parameters algebraically, and synthesize four two-unit clocks.
import numpy as np
from sympy.ntheory.modular import crt

# Positive rescaling and permutation of the output-relevant source coordinates.
names = ["a", "qa", "b", "qb", "d", "qd", "dd", "ad",
         "e", "u", "qu", "v", "qv", "g", "w", "qw"]
indices = [0, 7, 10, 3, 17, 16, 13, 11, 4, 1, 5, 14, 15, 19, 9, 6]
scales = np.array([16, 2, 1/32, 1/2, 16, 1/2, 1/16, 1/4,
                   1/16, 4, 16, 32, 8, 1/8, 1/32, 1/4], dtype=np.float64)
S = np.zeros((16, 21), dtype=np.float64)
R = np.zeros((21, 16), dtype=np.float64)
for k, (i, s) in enumerate(zip(indices, scales)):
    S[k, i] = s
    R[i, k] = 1/s
A = S @ W["W"] @ R
bb = S @ W["b"]
z0 = S @ W["h0"]
O = W["V"] @ R
assert np.array_equal(S @ W["W"], A @ S)
assert np.array_equal(W["V"], O @ S)
for k, name in enumerate(names):
    terms = [f"{A[k,j]:g}*{names[j]}" for j in np.flatnonzero(A[k])]
    print(f"{name}' = relu({' + '.join(terms)} + {bb[k]:g}); initial parameter {z0[k]:g}")
print("Normalized readout:\n", O, "\nOffset:", W["c"])

# An autonomous clock of length L has p'=relu(p+1-L*q),
# q'=relu(p+3-L-L*q), p in {0,...,L-1}, q=1 iff p=L-1.
# Its pulse phase is L-1-p_initial.
clock_lengths = [int(-A[i, i+1]) for i in (0, 2, 4)]
clock_phases = [int(L-1-z0[i]) for L, i in zip(clock_lengths, (0, 2, 4))]
La, Lb, Ld = clock_lengths
pa, pb, pd = clock_phases

# e[t] is the coincidence of qb[t-1] and qd[t-2].
pe, Pe = map(int, crt([Lb, Ld], [(pb+1) % Lb, (pd+2) % Ld]))

# For an event counter with modulus M and initial residue r,
# periodic input (phase p, period P) gives pulse phase
# p + (M-r-1)*P + 1, and period M*P.
def divide_event_clock(p, P, M, r):
    assert 0 <= r < M and 0 <= p < P
    return p + (M-r-1)*P + 1, M*P

Mu, Mv, Mw = [int(-A[i, i+1]) for i in (9, 11, 14)]
pu, Pu = divide_event_clock(pe, Pe, Mu, int(z0[9]))
pv, Pv = divide_event_clock(pu, Pu, Mv, int(z0[11]))

# g[t] is the coincidence of qa[t-2] and qv[t-1].
pg, Pg = map(int, crt([La, Pv], [(pa+2) % La, (pv+1) % Pv]))
pw, Pw = divide_event_clock(pg, Pg, Mw, int(z0[14]))

periods = np.array([Pu, Pe, Pw, Pg], dtype=np.int64)
phases = np.array([pu, pe, pw, pg], dtype=np.int64)
amplitudes = np.array([3, 4, 2, 5], dtype=np.float64)
assert np.array_equal(O[:, [10, 8, 15, 13]], np.diag(amplitudes))
print("Output periods:", periods)
print("Output pulse phases:", phases)

TW = np.zeros((8, 8), dtype=np.float64)
Tb = np.zeros(8, dtype=np.float64)
TV = np.zeros((4, 8), dtype=np.float64)
Th0 = np.zeros(8, dtype=np.float64)
for j, (L, p) in enumerate(zip(periods, phases)):
    assert 0 < p < L
    k = 2*j
    TW[k:k+2, k] = 1
    TW[k:k+2, k+1] = -int(L)
    Tb[k:k+2] = [1, 3-int(L)]
    Th0[k] = int(L)-1-int(p)
    TV[j, k+1] = amplitudes[j]

np.savez("/work/answer.npz", W=TW, b=Tb, V=TV,
         c=np.array(W["c"], dtype=np.float64), h0=Th0)
np.savez("/work/algebraic_design.npz", A=A, b=bb, z0=z0, V=O,
         periods=periods, phases=phases, indices=indices, scales=scales)

# These are supplied/constructed initial parameters, not simulated states.
inputs = np.zeros((2, 21), dtype=np.float64)
inputs[0] = W["h0"]
inputs[1, :8] = Th0
np.save("/work/initial_checks.npy", inputs)
print("Target initial parameters:", Th0)
print("Saved /work/answer.npz and EXECUTE inputs.")
