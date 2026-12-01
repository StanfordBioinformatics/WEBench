# WHY: Final weights-only review of the answer file: nonzero pattern per unit, spare units all zero, magnitude limit, dtype/shape; no network is run.
import numpy as np, sys
sys.path.insert(0, '/work')
from build_gru import IDX
np.set_printoptions(linewidth=220, precision=8)
a = np.load('/work/answer.npz')
H = 45
names = {v: k for k, v in IDX.items()}
for i in range(16): names[i] = f"P{i}"
print({k: (a[k].shape, a[k].dtype, bool(np.isfinite(a[k]).all()), float(np.abs(a[k]).max())) for k in a.files})
print("spare units 28..44: rows zero:", all(not np.any(a['W_hh'][g * H + 28:g * H + 45]) and not np.any(a['W_ih'][g * H + 28:g * H + 45]) and not np.any(a['b_ih'][g * H + 28:g * H + 45]) and not np.any(a['b_hh'][g * H + 28:g * H + 45]) for g in range(3)),
      " cols zero:", not np.any(a['W_hh'][:, 28:]), " V cols zero:", not np.any(a['V'][:, 28:]))
for i in range(16, 28):
    print("unit", i, names[i])
    for gname, off in (("r", 0), ("z", H), ("n", 2 * H)):
        row = a['W_hh'][off + i]; nz = np.nonzero(row)[0]
        print(f"   {gname}: W_ih={a['W_ih'][off + i].tolist()} b_ih={a['b_ih'][off + i]!r} b_hh={a['b_hh'][off + i]!r} W_hh: " + ", ".join(f"{names.get(int(j), int(j))}:{row[j]!r}" for j in nz))
print("V (nonzero columns):")
for j in np.nonzero(np.any(a['V'] != 0, axis=0))[0]:
    print("  ", names.get(int(j), int(j)), a['V'][:, j].tolist())
print("c", a['c'].tolist())
