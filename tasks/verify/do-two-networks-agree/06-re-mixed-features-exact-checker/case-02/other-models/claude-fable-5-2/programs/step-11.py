# WHY: Understand how the bump-unit differences propagate: structure of the canonical layer-3 expressions (coefficients on normal vs bump layer-2 groups, signs), output coefficients, and which layer-3 groups are bump-like. Weight-only algebra on the what-if (force-paired) canonical expressions.
import numpy as np, pickle
from fractions import Fraction as F
from collections import Counter
S = pickle.load(open("/work/state_whatif.pkl", "rb"))
cert, U, exprs, members3 = S["cert"], S["U"], S["exprs"], S["members3"]
S0 = pickle.load(open("/work/state.pkl", "rb"))
pairs = pickle.load(open("/work/pairs_l2.pkl", "rb"))
bump = pickle.load(open("/work/bump_lp.pkl", "rb"))
# layer-2 groups (what-if): classify groups as perturbed-bump, matched-bump, normal
grpA2 = cert['A']['group'][1]; kindA2 = cert['A']['kind'][1]; scA2 = cert['A']['scale'][1]
pert_groups = {grpA2[ia]: (ia, ib, r, d) for (ia, ib, r, d, dc) in pairs}
bump_groups = set(grpA2[i] for (N, i) in bump if N == 'A')
allg2 = sorted(set(grpA2[i] for i in range(256) if kindA2[i] == 2))
print("layer-2 groups in A:", len(allg2), "bump groups:", len(bump_groups), "perturbed:", len(pert_groups))
# canonical layer-3 expressions: e3[n] = z/s for first member
def canon3(gid):
    N0, i0 = members3[gid][0][0], members3[gid][0][1]
    s0 = cert[N0]['scale'][2][i0]
    return {v: c / s0 for v, c in exprs[N0][2][i0].items()}
outA = {}
# output expression of A (what-if)
def layer4_expr(N):
    import numpy as np
    W4 = [F(float(v)) for v in np.asarray(W[f"{N}_W4"]).ravel()]; b4 = F(float(np.asarray(W[f"{N}_b4"]).ravel()[0]))
    e = {'c': b4}
    for j in range(256):
        k = cert[N]['kind'][2][j]
        if W4[j] == 0: continue
        if k == 2:
            v = ('g', 3, cert[N]['group'][2][j]); e[v] = e.get(v, 0) + W4[j] * cert[N]['scale'][2][j]
        elif k == 1:
            for v, c in exprs[N][2][j].items(): e[v] = e.get(v, 0) + W4[j] * c
    return {v: c for v, c in e.items() if c != 0}
yA = layer4_expr('A'); yB = layer4_expr('B')
print("output exprs equal:", yA == yB, " terms:", len(yA))
cnt = Counter(('c' if v == 'c' else v[0] + (str(v[1]) if v[0] == 'g' else '')) for v in yA)
print("output expr term types:", dict(cnt))
eta = {v[2]: float(c) for v, c in yA.items() if v != 'c' and v[0] == 'g' and v[1] == 2}
print("direct output coefs on layer-2 groups (via kind-1 layer-3 units): n=%d, on bump groups: %d, on perturbed: %d" % (len(eta), sum(1 for g in eta if g in bump_groups), sum(1 for g in eta if g in pert_groups)))
print("   sample:", list(eta.items())[:8])
theta = {v[2]: float(c) for v, c in yA.items() if v != 'c' and v[0] == 'g' and v[1] == 3}
print("output coefs on layer-3 groups: n=%d  pos %d neg %d; |theta| min %.4g max %.4g" % (len(theta), sum(1 for t in theta.values() if t > 0), sum(1 for t in theta.values() if t < 0), min(abs(t) for t in theta.values()), max(abs(t) for t in theta.values())))
# layer-3 group structure
stats = []
for gid in sorted(members3):
    e = canon3(gid)
    nx = sum(1 for v in e if v != 'c' and v[0] == 'x')
    g1 = [float(c) for v, c in e.items() if v != 'c' and v[0] == 'g' and v[1] == 1]
    g2n = [float(c) for v, c in e.items() if v != 'c' and v[0] == 'g' and v[1] == 2 and v[2] not in bump_groups]
    g2b = [float(c) for v, c in e.items() if v != 'c' and v[0] == 'g' and v[1] == 2 and v[2] in bump_groups]
    stats.append((gid, float(e.get('c', 0)), nx, len(g1), len(g2n), sum(1 for c in g2n if c > 0), len(g2b), sum(1 for c in g2b if c > 0), float(U[(3, gid)]), theta.get(gid, 0.0)))
print("gid, const, nx, n_g1, n_g2normal, (pos), n_g2bump, (pos), U, theta")
for s in stats[:30]:
    print("  ", s[0], round(s[1], 3), s[2], s[3], s[4], s[5], s[6], s[7], round(s[8], 2), round(s[9], 4))
tt = Counter((s[4] > 0, s[6] > 0, (s[5] == 0), (s[7] == 0)) for s in stats)
print("layer-3 group types (has normal g2, has bump g2, normal all-neg, bump all-neg):", dict(tt))
# kind-0/1 layer-3 units and their dependence on bump groups
for N in "A":
    for i in range(256):
        k = cert[N]['kind'][2][i]
        if k != 2:
            e = exprs[N][2][i]
            nb = sum(1 for v in e if v != 'c' and v[0] == 'g' and v[1] == 2 and v[2] in bump_groups)
            nn = sum(1 for v in e if v != 'c' and v[0] == 'g' and v[1] == 2 and v[2] not in bump_groups)
            print("   A layer-3 unit", i, "kind", k, "n bump g2:", nb, "n normal g2:", nn, "const %.4g" % float(e.get('c', 0)))
# sizes of omega for bump groups in canonical units: sum_n |theta_n * omega_nm| * U2_m
