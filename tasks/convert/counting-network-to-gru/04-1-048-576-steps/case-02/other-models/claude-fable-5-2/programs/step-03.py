# WHY: Weights-only check of my structural reading: rescale each unit by the power-of-two scale I inferred and print the normalized equations (should show clean 0/±1/counter constants).
import numpy as np, json
np.set_printoptions(linewidth=250, precision=6, suppress=True)
Wm, U, b, V, c = W['W'], W['U'], W['b'], W['V'], W['c']
n = 52
s = np.zeros(n)
names = {}
# const / first-step
s[2] = 1/8; names[2] = 'const'
s[36] = 1/16; names[36] = 'first'
# automaton transition units: scale so active value = 1
Tunits = [i for i in range(n) if np.any(U[i, :2] != 0)]
for i in Tunits:
    s[i] = 2*abs(U[i, 0]); 
# counters
s[33] = 1/16; names[33] = 'n1'
s[12] = 2; names[12] = 'e1'
s[27] = 16; names[27] = 'n2'
s[21] = 2; names[21] = 'e2'
pos = [11, 7, 48, 30, 47, 19, 50, 18]; pos_s = [8, 1/4, 1/16, 1/4, 4, 1/4, 16, 16]
neg = [20, 14, 0, 24, 46, 10, 34, 25]; neg_s = [1/16, 1/2, 2, 1/8, 1/4, 8, 1/16, 8]
for k, (i, sc) in enumerate(zip(pos, pos_s)): s[i] = sc; names[i] = f'p{k}'
for k, (i, sc) in enumerate(zip(neg, neg_s)): s[i] = sc; names[i] = f'm{k}'
for i, sc, nm in [(3, .5, 'gneg'), (39, 16, 'gpos'), (32, 2, 'r0p_in'), (13, .5, 'r0m_in'), (1, 4, 'r0p'), (35, .5, 'r0m'),
                  (8, 16, 'r1p_in'), (9, 1, 'r1m_in'), (29, 1/16, 'r1p'), (17, 1/8, 'r1m'),
                  (15, 1/4, 'r2p_in'), (43, 4, 'r2m_in'), (38, 8, 'r2p'), (51, 16, 'r2m')]:
    s[i] = sc; names[i] = nm
assert np.all(s > 0)
# automaton structure
sym = {}
for i in Tunits:
    a = np.sign(U[i, :2]).astype(int)
    sym[i] = ('p' if a[0] > 0 else 'm') + ('p' if a[1] > 0 else 'm')
src_group = {}
for i in Tunits:
    src_group[i] = tuple(sorted(j for j in np.nonzero(Wm[i])[0] if j in Tunits))
groups = sorted(set(src_group.values()))
print("groups (as source sets):", groups)
# D group = units fed by const unit 2
gD = [g for g in groups if any(Wm[i, 2] != 0 for i in Tunits if src_group[i] == g)]
print("D group:", gD)
Wn = (Wm * s[None, :]) / s[:, None]
Un = U / s[:, None]
bn = b / s
Vn = V * s[None, :]
gname = {}
# name groups: D = fed by const; others named by examining; assign letters
for g in groups:
    if g == gD[0]: gname[g] = 'D'
rest = [g for g in groups if g not in gname]
# A = 2-element group containing a unit from D ; B = other 2-element group; C = 6-element group
for g in rest:
    if len(g) == 6: gname[g] = 'C'
for g in rest:
    if len(g) == 2:
        # which contains a unit whose source group is D?
        if any(src_group[j] == gD[0] for j in g): gname[g] = 'A'
        else: gname[g] = 'B'
print({gname[g]: g for g in groups})
member = {}
for g in groups:
    for j in g: member[j] = gname[g]
for i in Tunits:
    names[i] = f"T[{gname[src_group[i]]},{sym[i]}]->{member[i]}"
assert len(names) == 52
def nm(j): return f"{names[j]}({j})"
for i in range(n):
    nz = np.nonzero(Wn[i])[0]
    print(f"{nm(i):>22s} = relu( {bn[i]:+g} + {Un[i]}·x  " + " ".join(f"{Wn[i,j]:+g}*{names[j]}" for j in nz) + " )")
print()
for o in range(4):
    nz = np.nonzero(Vn[o])[0]
    print(f"out{o} = {c[o]:+g} " + " ".join(f"{Vn[o,j]:+g}*{names[j]}" for j in nz))
json.dump({'names': {int(k): v for k, v in names.items()}, 'scale': s.tolist(), 'Tunits': [int(i) for i in Tunits],
           'sym': {int(k): v for k, v in sym.items()}, 'src': {int(i): gname[src_group[i]] for i in Tunits},
           'dst': {int(i): member[i] for i in Tunits}}, open('/work/structure.json', 'w'))
