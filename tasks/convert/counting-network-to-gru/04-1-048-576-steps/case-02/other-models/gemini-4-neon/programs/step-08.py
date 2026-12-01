# WHY: Generate /work/test_inputs.npy (8 sequences of length 4096 covering random graded-law sequences and targeted edge cases) and /work/diag_mod2.npz (M1=2, M2=69, bit-identical Counter 2 & S&H 2 to answer.npz) for EXECUTE verification.
import numpy as np

rng = np.random.default_rng(20261128)
T = 4096
X = np.zeros((8, T, 3), dtype=np.float64)

levels = (2 * np.arange(128) - 127) / 128.0

# Seqs 0..3: exact public graded input law
for s in range(4):
    X[s, :, 0] = rng.choice([-1.0, 1.0], size=T)
    X[s, :, 1] = rng.choice([-1.0, 1.0], size=T)
    X[s, :, 2] = rng.choice(levels, size=T)

# Seq 4: Max increment stress test: (+1, +1) everywhere -> stays in S0 forever -> I_t=1 for all t>=2 (29 Counter 1 wraps!)
X[4, :, 0] = 1.0
X[4, :, 1] = 1.0
X[4, :, 2] = np.concatenate([[1.0, -1.0, 0.0], rng.uniform(-1.0, 1.0, size=T - 3)])

# Seq 5: Boundary test:
# - t=1..137 (0-indexed 0..136): (+1, +1) -> stays in S0; at t=137, C1=136
# - t=138 (idx 137): (+1, -1) -> S0->S1; C1=137
# - t=139 (idx 138): (-1, -1) -> S1->S3; C1=138 (all_ones!), state=S3!
# - t=140..149 (idx 139..148): (+1, +1) -> S3->S3; I_t=0 for 10 steps while C1=138!
# - t=150 (idx 149): (+1, -1) -> S3->S1; still I_150=0, now state=S1!
# - t=151 (idx 150): (-1, -1) -> S1->S3; I_151=1 -> WRAPS C1: 138->0 and fires p_151=1! And next state=S3 so I_152=0!
# - t=152..155 (idx 151..154): (+1, +1) -> S3->S3; I_t=0 right after wrap!
# - t=156 (idx 155): (-1, +1) -> S3->S2; then t=157 (idx 156): (-1, -1) -> S2->S0
# - Remaining steps: random graded law with extremes +-1 in x[2]
X[5, :, 0] = rng.choice([-1.0, 1.0], size=T)
X[5, :, 1] = rng.choice([-1.0, 1.0], size=T)
X[5, :, 2] = rng.choice(np.concatenate([levels, [-1.0, 0.0, 1.0]]), size=T)
X[5, 0:137, 0] = 1.0;  X[5, 0:137, 1] = 1.0
X[5, 137, 0] = 1.0;    X[5, 137, 1] = -1.0
X[5, 138, 0] = -1.0;   X[5, 138, 1] = -1.0
X[5, 139:149, 0] = 1.0; X[5, 139:149, 1] = 1.0
X[5, 149, 0] = 1.0;    X[5, 149, 1] = -1.0
X[5, 150, 0] = -1.0;   X[5, 150, 1] = -1.0
X[5, 151:155, 0] = 1.0; X[5, 151:155, 1] = 1.0
X[5, 155, 0] = -1.0;   X[5, 155, 1] = 1.0
X[5, 156, 0] = -1.0;   X[5, 156, 1] = -1.0

# Seq 6: S&H 1 extreme +1.0 then -1.0 forever, random DFA
X[6, :, 0] = rng.choice([-1.0, 1.0], size=T)
X[6, :, 1] = rng.choice([-1.0, 1.0], size=T)
X[6, 0, 2] = 1.0
X[6, 1:, 2] = -1.0

# Seq 7: S&H 1 extreme -1.0 then +1.0 forever, random DFA
X[7, :, 0] = rng.choice([-1.0, 1.0], size=T)
X[7, :, 1] = rng.choice([-1.0, 1.0], size=T)
X[7, 0, 2] = -1.0
X[7, 1:, 2] = 1.0

np.save('/work/test_inputs.npy', X)
print("Saved /work/test_inputs.npy:", X.shape, X.dtype)

# Build diag_mod2.npz by modifying ONLY Counter 1's start value S1 from 256-139=117 to 256-2=254 in answer.npz!
# That guarantees Counter 2, pulse q_t, S&H 2, delay line, automaton, clock, and V are 100% BIT-FOR-BIT IDENTICAL to answer.npz!
ans = dict(np.load('/work/answer.npz'))
H = 51
W_ih = ans['W_ih'].copy()
W_hh = ans['W_hh'].copy()
b_ih = ans['b_ih'].copy()
b_hh = ans['b_hh'].copy()

CNT1_BITS = list(range(18, 26))
S1_diag = 256 - 2  # = 254 = 0b11111110 (bit 0 is 0, bits 1..7 are 1)
k = 8
for j, idx in enumerate(CNT1_BITS):
    sj = 1 if ((S1_diag >> j) & 1) else -1
    # Clear r and n rows for Counter 1 bit idx
    W_hh[idx, :] = 0.0
    b_ih[idx] = 0.0
    b_hh[idx] = 0.0
    W_hh[2*H + idx, :] = 0.0
    b_ih[2*H + idx] = 0.0
    b_hh[2*H + idx] = 0.0
    if sj == -1:
        b_ih[idx] = 100.0
        b_ih[2*H + idx] = -50.0
        W_hh[2*H + idx, idx] = -100.0
    else:
        b_hh[idx] = 100.0 * (k - 1)
        for m in range(k):
            W_hh[idx, CNT1_BITS[m]] = -100.0
        b_ih[2*H + idx] = 50.0
        W_hh[2*H + idx, idx] = -100.0

np.savez('/work/diag_mod2.npz', W_ih=W_ih, W_hh=W_hh, b_ih=b_ih, b_hh=b_hh, V=ans['V'], c=ans['c'])
print("Saved /work/diag_mod2.npz (M1=2, M2=69; Counter 2 & S&H 2 bit-identical to answer.npz)")
