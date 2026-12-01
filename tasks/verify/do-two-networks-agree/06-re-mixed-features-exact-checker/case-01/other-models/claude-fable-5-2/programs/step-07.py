# WHY: Examine how the "special" layer-2 units (all-negative g coefficients, large constant) feed into layer 3: outgoing weight patterns in W3, and what layer-3 units look like (coefficients on special vs normal layer-2 groups), to understand the gadget structure.
import sys, pickle
sys.path.insert(0, '/work')
import lib
from fractions import Fraction as F
import numpy as np
res = pickle.load(open('/work/res0.pkl', 'rb'))
Wd = lib.load()
g = res['gexpr']; U = res['U']
def is_special2(N, i):
    if res['kind'][(N, 2, i)] != 2: return False
    e = g[(2, res['group'][(N, 2, i)])]
    return all(v < 0 for k, v in e.items() if k != 'c') and e.get('c', 0) > 0 and not any(k[0] == 'x' for k in e if k != 'c')
for N in 'AB':
    sp = np.array([is_special2(N, i) for i in range(256)])
    k2 = np.array([res['kind'][(N, 2, i)] for i in range(256)])
    W3 = Wd[N + '_W3']
    print(N, "special layer2 units:", sp.sum(), " normal kind2:", ((k2 == 2) & ~sp).sum())
    out_sp = W3[:, sp]; out_no = W3[:, (k2 == 2) & ~sp]
    print("  W3 cols special: nnz frac", np.count_nonzero(out_sp) / out_sp.size, "abs mean", np.abs(out_sp).mean(), " min", out_sp.min(), "max", out_sp.max())
    print("  W3 cols normal:  nnz frac", np.count_nonzero(out_no) / out_no.size, "abs mean", np.abs(out_no).mean(), " min", out_no.min(), "max", out_no.max())
    # per layer-3 unit: stats on special inputs
    k3 = np.array([res['kind'][(N, 3, i)] for i in range(256)])
    rows = []
    for i in range(256):
        ws = W3[i, sp]; wn = W3[i, (k2 == 2) & ~sp]
        rows.append((i, k3[i], np.count_nonzero(ws), (ws > 0).sum(), (ws < 0).sum(), np.abs(ws).sum(), np.count_nonzero(wn), np.abs(wn).sum(), Wd[N + '_b3'][i], Wd[N + '_W4'][0, i]))
    rows = np.array(rows)
    print("  layer-3 units: [idx kind nnz_sp npos_sp nneg_sp abs_sp nnz_norm abs_norm b3 w4] first 25")
    np.set_printoptions(linewidth=200, suppress=True)
    print(rows[:25])
    # how many layer-3 units have all-nonpositive special weights etc.
    print("  count layer3 units w/ zero special inputs:", (rows[:, 2] == 0).sum(), " all-pos special:", ((rows[:, 4] == 0) & (rows[:, 2] > 0)).sum(), " all-neg special:", ((rows[:, 3] == 0) & (rows[:, 2] > 0)).sum())
