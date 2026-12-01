# WHY: Confirm the saved answer equals a fresh build of the stated design, check which automaton transition units were exercised in earlier passes (returned states), and prepare a last set of structured test inputs (constant-symbol, alternating, long dwell in state B, constant extreme x2).
import numpy as np, sys
sys.path.insert(0, '/work'); import build_gru
arrs, info = build_gru.build()
A = np.load('/work/answer.npz')
print("answer.npz identical to fresh build:", all(np.array_equal(arrs[k], A[k]) for k in arrs), sorted(A.files))
for pth in ('/work/pass_1.npz', '/work/pass_3.npz'):
    r = np.load(pth); hc = r['answer__state']
    print(pth, "activations per transition unit:", hc[:, :, 2:18].sum(axis=(0, 1)).astype(int))
rng = np.random.default_rng(424242)
T = 4096
def law(T):
    x = np.zeros((T, 3))
    x[:, 0] = rng.choice([-1.0, 1.0], size=T)
    x[:, 1] = rng.choice([-1.0, 1.0], size=T)
    x[:, 2] = (2 * rng.integers(0, 128, size=T) - 127) / 128.0
    return x
S = {'pp': (1, 1), 'pm': (1, -1), 'mp': (-1, 1), 'mm': (-1, -1)}
def with_syms(pattern_fn):
    x = law(T)
    for t in range(T):
        x[t, 0], x[t, 1] = S[pattern_fn(t)]
    return x
seqs = []
seqs.append(with_syms(lambda t: 'mm' if t % 2 == 0 else 'pp'))          # alternate mm, pp
seqs.append(with_syms(lambda t: 'mm'))                                   # all mm
seqs.append(with_syms(lambda t: 'pm'))                                   # all pm
seqs.append(with_syms(lambda t: 'mp'))                                   # all mp
seqs.append(with_syms(lambda t: ['pm', 'mm'][t] if t < 2 else 'pp'))     # go to B then dwell
x = law(T); x[:, 2] = 127 / 128; seqs.append(x)                          # constant +max x2
x = law(T); x[:, 2] = -127 / 128; seqs.append(x)                         # constant -max x2
x = law(T); x[:, 0] = 1.0; x[:, 1] = 1.0; x[:, 2] = np.where(np.arange(T) % 2 == 0, 127 / 128, -127 / 128); seqs.append(x)  # all pp, alternating extremes
XC = np.stack(seqs); np.save('/work/inputsC.npy', XC); print(XC.shape)
