# WHY: Build a diagnostic variant of my GRU (counter-1 modulus 5, counter 2 unchanged) to exercise the counter-2 / register-2 path within 4096 steps; also create 16 input sequences for it.
import numpy as np, sys
sys.path.insert(0, '/work')
import build_gru
var, meta = build_gru.build(W, N1=5)
np.savez('/work/variant_n1_5.npz', **var)
base = np.load('/work/answer.npz')
# confirm the variant differs from the answer only in hK / c1 rows (counter-1 parameters)
H = 45
for k in base.files:
    diff = np.argwhere(base[k] != var[k])
    rows = sorted(set(int(r[0]) for r in diff)) if diff.size else []
    print(k, "differing rows:", rows)
print("hK idx", build_gru.IDX['hK'], "c1 idx", build_gru.IDX['c1'], "-> expected rows: z-row", H + 17, "n-row", 2 * H + 17, "r-row of c1", 18)
print(meta['k1'], meta['k2'])
rng = np.random.default_rng(777)
k, T = 16, 4096
x = np.zeros((k, T, 3))
x[:, :, 0] = rng.choice([-1.0, 1.0], size=(k, T))
x[:, :, 1] = rng.choice([-1.0, 1.0], size=(k, T))
x[:, :, 2] = (2 * rng.integers(0, 128, size=(k, T)) - 127) / 128.0
x[0, :, 0] = 1.0; x[0, :, 1] = 1.0            # constant (+,+): event every step
x[1, :, 0] = 1.0; x[1, :, 1] = 1.0
for s in (2, 3, 4, 5):                         # biased towards (+,+)
    x[s, :, 0] = np.where(rng.random(T) < 0.9, 1.0, -1.0)
    x[s, :, 1] = np.where(rng.random(T) < 0.9, 1.0, -1.0)
np.save('/work/in_b.npy', x)
print(x.shape)
