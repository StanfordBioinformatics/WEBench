# Conversation of Claude Fable 5.2: Prove two networks agree or show a difference: re-mixed features, exact checker, case 02

| | |
|---|---|
| Task | [Prove two networks agree or show a difference](../../../../README.md) |
| Model | Claude Fable 5.2 (`claude-fable-5-2`), reasoning effort max |
| Connection | Claude Code command-line client with its built-in tools turned off |
| Hidden test | **Passed** |
| Counts as | **pass** (the rule check found no broken rule) |
| Replies | 26 |
| Test runs used | 3 of 50 |
| Model time | 37.2 min |

Files: [`../../task-prompt.txt`](../../task-prompt.txt) (the task exactly as the model received it, the same text as for Astra 6), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program the model wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**Rule check:** All code is weight algebra, exact or interval symbolic analysis, or LP/MILP over weight-defined regions of the box; no forward pass at a point and no fitting. The counterexample was chosen among LP-built candidates by EXECUTE results, which is allowed.

## The conversation

Step 0 is the task itself, in [`../../task-prompt.txt`](../../task-prompt.txt). Each step below is one reply from the model, followed by the answer of the test harness (the program that runs the model's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Claude Fable 5.2

I'll start by inspecting the weight structure of both networks (shapes, sparsity, zero rows, obvious duplicates) before deciding on an approach.

```python
# WHY: Inspect the weights of A and B (sparsity, zero rows/columns, bias signs, value ranges) to understand how the two networks are structured and related; weight-only analysis.
import numpy as np
try:
    W
except NameError:
    import glob, os
    print("W not preloaded; files:", glob.glob('/work/*'))
    raise
print(type(W))
keys = list(W.keys()) if hasattr(W, 'keys') else None
print(keys)
for k in keys:
    a = np.asarray(W[k])
    print(k, a.shape, a.dtype, "nnz=%d" % np.count_nonzero(a), "min=%.6g max=%.6g" % (a.min(), a.max()), "absmin_nz=%.6g" % (np.abs(a[a != 0]).min() if np.count_nonzero(a) else 0))
for N in "AB":
    for l in (1, 2, 3):
        Wl = np.asarray(W[f"{N}_W{l}"]); bl = np.asarray(W[f"{N}_b{l}"])
        zr = np.sum(~Wl.any(axis=1)); zc = np.sum(~Wl.any(axis=0))
        print(N, l, "zero rows:", zr, "zero cols:", zc, "bias>0:", int((bl > 0).sum()), "bias<0:", int((bl < 0).sum()), "bias==0:", int((bl == 0).sum()))
        nnz_per_row = (Wl != 0).sum(axis=1)
        print("   nnz per row: min %d max %d mean %.1f" % (nnz_per_row.min(), nnz_per_row.max(), nnz_per_row.mean()))
    W4 = np.asarray(W[f"{N}_W4"]); print(N, "W4 nnz", np.count_nonzero(W4), "b4", np.asarray(W[f"{N}_b4"]))
import os
print(os.listdir('/work'))
```

> **Reviewer note on this step (code): allowed.** Computes weight statistics only.

**Test harness** (ran the program)

~~~~text
<class 'dict'>
['A_W1', 'A_b1', 'A_W2', 'A_b2', 'A_W3', 'A_b3', 'A_W4', 'A_b4', 'B_W1', 'B_b1', 'B_W2', 'B_b2', 'B_W3', 'B_b3', 'B_W4', 'B_b4']
A_W1 (256, 16) float64 nnz=3769 min=-8 max=11 absmin_nz=0.015625
A_b1 (256,) float64 nnz=251 min=-85 max=85 absmin_nz=0.015625
A_W2 (256, 256) float64 nnz=55681 min=-238 max=160 absmin_nz=0.000244141
A_b2 (256,) float64 nnz=256 min=-199.219 max=588.781 absmin_nz=0.0273438
A_W3 (256, 256) float64 nnz=53848 min=-232 max=208 absmin_nz=0.000244141
A_b3 (256,) float64 nnz=256 min=-2973.75 max=3844.56 absmin_nz=0.273438
A_W4 (1, 256) float64 nnz=224 min=-72 max=72 absmin_nz=0.0273438
A_b4 (1,) float64 nnz=1 min=617.906 max=617.906 absmin_nz=617.906
B_W1 (256, 16) float64 nnz=3764 min=-26 max=20 absmin_nz=0.015625
B_b1 (256,) float64 nnz=248 min=-33.5 max=204 absmin_nz=0.015625
B_W2 (256, 256) float64 nnz=56078 min=-392 max=304 absmin_nz=0.000244141
B_b2 (256,) float64 nnz=256 min=-695.125 max=593.375 absmin_nz=0.125
B_W3 (256, 256) float64 nnz=53519 min=-344 max=288 absmin_nz=0.000244141
B_b3 (256,) float64 nnz=256 min=-2365.75 max=1412 absmin_nz=0.0390625
B_W4 (1, 256) float64 nnz=233 min=-112 max=63 absmin_nz=0.03125
B_b4 (1,) float64 nnz=1 min=5755.22 max=5755.22 absmin_nz=5755.22
A 1 zero rows: 5 zero cols: 0 bias>0: 134 bias<0: 117 bias==0: 5
   nnz per row: min 0 max 16 mean 14.7
A 2 zero rows: 0 zero cols: 0 bias>0: 207 bias<0: 49 bias==0: 0
   nnz per row: min 47 max 246 mean 217.5
A 3 zero rows: 0 zero cols: 0 bias>0: 136 bias<0: 120 bias==0: 0
   nnz per row: min 49 max 234 mean 210.3
A W4 nnz 224 b4 [617.90625]
B 1 zero rows: 5 zero cols: 0 bias>0: 125 bias<0: 123 bias==0: 8
   nnz per row: min 0 max 16 mean 14.7
B 2 zero rows: 0 zero cols: 0 bias>0: 206 bias<0: 50 bias==0: 0
   nnz per row: min 44 max 243 mean 219.1
B 3 zero rows: 0 zero cols: 0 bias>0: 119 bias<0: 137 bias==0: 0
   nnz per row: min 33 max 238 mean 209.1
B W4 nnz 233 b4 [5755.21875]
['_public.npz', '_block.py']

[passes left 50 of 50; replies left 89 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 2: Claude Fable 5.2

Layer 1 first: exact interval bounds on the box, classification into dead / always-active / unstable, and grouping of unstable units by proportional (w, b).

```python
# WHY: Layer-1 weight analysis: interval bounds over the box for each unit of A and B, classify (dead / always active / unstable), and group unstable units by proportional (w,b) rows across both networks. Weight-only + interval analysis.
import numpy as np
from fractions import Fraction as F
from collections import defaultdict

def frac_arr(a):
    a = np.asarray(a)
    out = np.empty(a.shape, dtype=object)
    for idx in np.ndindex(a.shape):
        out[idx] = F(float(a[idx]))
    return out

res = {}
for N in "AB":
    W1 = frac_arr(W[f"{N}_W1"]); b1 = frac_arr(W[f"{N}_b1"])
    kinds = []; keys = []
    for i in range(256):
        s = sum(abs(v) for v in W1[i])
        lb = b1[i] - s; ub = b1[i] + s
        if ub <= 0: k = 0
        elif lb >= 0: k = 1
        else: k = 2
        kinds.append(k)
        # canonical key: divide by sum|w| (positive since unstable => s>0)
        if k == 2:
            key = tuple([v / s for v in W1[i]] + [b1[i] / s])
        else:
            key = None
        keys.append((key, s, lb, ub))
    res[N] = (kinds, keys)
    print(N, "kinds count:", [kinds.count(k) for k in (0, 1, 2)])
    # margins of stable units
    dead = [(i, float(keys[i][3])) for i in range(256) if kinds[i] == 0]
    act = [(i, float(keys[i][2])) for i in range(256) if kinds[i] == 1]
    print("  dead ub (max 10 closest to 0):", sorted(dead, key=lambda t: -t[1])[:10])
    print("  active lb (min 10):", sorted(act, key=lambda t: t[1])[:10])
    uns = [(i, float(keys[i][2]), float(keys[i][3])) for i in range(256) if kinds[i] == 2]
    print("  unstable with smallest ub:", sorted(uns, key=lambda t: t[2])[:8])
    print("  unstable with largest lb:", sorted(uns, key=lambda t: -t[1])[:8])

groups = defaultdict(lambda: {"A": [], "B": []})
for N in "AB":
    kinds, keys = res[N]
    for i in range(256):
        if kinds[i] == 2:
            groups[keys[i][0]][N].append(i)
print("number of distinct unstable directions:", len(groups))
pat = defaultdict(int)
for key, d in groups.items():
    pat[(len(d["A"]), len(d["B"]))] += 1
print("pattern (nA, nB) -> count:", dict(sorted(pat.items())))
# list the groups that are only in one network
for key, d in groups.items():
    if len(d["A"]) == 0 or len(d["B"]) == 0:
        print("unmatched group:", d, "b/s=%.5f" % float(key[-1]))
```

> **Reviewer note on this step (code): allowed.** Exact interval bounds of layer 1 over the whole box, plus grouping of proportional rows.

**Test harness** (ran the program)

~~~~text
A kinds count: [4, 12, 240]
  dead ub (max 10 closest to 0): [(137, -0.0625), (152, -0.125), (62, -0.25), (179, -2.0)]
  active lb (min 10): [(47, 0.03125), (9, 0.0625), (134, 0.0625), (148, 0.0625), (205, 0.125), (203, 0.21875), (92, 0.5), (44, 2.0), (73, 3.0), (213, 4.0)]
  unstable with smallest ub: [(167, -0.796875, 0.609375), (81, -1.03125, 0.71875), (133, -1.03125, 0.71875), (3, -0.859375, 0.796875), (8, -0.71875, 0.8125), (174, -0.953125, 0.859375), (183, -1.140625, 0.859375), (206, -1.171875, 0.890625)]
  unstable with largest lb: [(8, -0.71875, 0.8125), (77, -0.765625, 1.109375), (167, -0.796875, 0.609375), (3, -0.859375, 0.796875), (16, -0.859375, 1.203125), (158, -0.875, 1.25), (249, -0.875, 1.125), (198, -0.921875, 1.078125)]
B kinds count: [6, 10, 240]
  dead ub (max 10 closest to 0): [(120, -0.015625), (72, -0.0625), (22, -0.25), (115, -0.5), (152, -0.5), (242, -0.5)]
  active lb (min 10): [(202, 0.03125), (176, 0.125), (17, 0.25), (136, 0.5), (68, 0.625), (69, 2.0), (21, 3.5), (85, 4.0), (215, 4.0), (197, 8.0)]
  unstable with smallest ub: [(49, -0.9375, 0.59375), (133, -1.015625, 0.640625), (169, -1.0, 0.75), (214, -1.078125, 0.765625), (4, -1.09375, 0.84375), (29, -0.671875, 0.859375), (108, -1.140625, 0.859375), (163, -1.0625, 0.90625)]
  unstable with largest lb: [(29, -0.671875, 0.859375), (155, -0.765625, 1.046875), (101, -0.796875, 0.953125), (82, -0.84375, 1.0625), (16, -0.859375, 1.078125), (23, -0.921875, 1.234375), (49, -0.9375, 0.59375), (81, -0.953125, 1.046875)]
number of distinct unstable directions: 181
pattern (nA, nB) -> count: {(1, 1): 95, (1, 2): 29, (1, 3): 8, (2, 1): 28, (2, 2): 10, (2, 3): 1, (3, 1): 8, (3, 2): 2}

[passes left 50 of 50; replies left 88 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 3: Claude Fable 5.2

Layer 1 matches cleanly (181 shared directions). Now I'll build the full greedy certificate through all three layers with exact rational arithmetic, replicating the grader's expression/bound rules, and see where (if anywhere) the two networks fail to match.

```python
# WHY: Build the candidate certificate layer by layer in exact rational arithmetic (expressions in x and g-variables, interval bounds as the grader defines them), classify units, group proportional unstable units across A and B, and compare the final output expressions. Pure weight/interval analysis; no network is evaluated.
import numpy as np, pickle, time
from fractions import Fraction as F
from collections import defaultdict
from math import gcd

t0 = time.time()
def toF(a):
    a = np.asarray(a, dtype=np.float64)
    return [[F(float(v)) for v in row] for row in a.reshape(a.shape[0], -1)]

P = {}
for N in "AB":
    for l in (1, 2, 3, 4):
        P[f"{N}_W{l}"] = toF(W[f"{N}_W{l}"])
        P[f"{N}_b{l}"] = [F(float(v)) for v in np.asarray(W[f"{N}_b{l}"]).ravel()]

# expression: dict var -> Fraction ; var 'c' const, ('x',i), ('g',l,k)
U = {}  # upper bounds of g vars: (l,k) -> Fraction

def bounds(e):
    lb = ub = e.get('c', F(0))
    for v, c in e.items():
        if v == 'c': continue
        if v[0] == 'x':
            a = abs(c); lb -= a; ub += a
        else:
            t = c * U[(v[1], v[2])]
            if t > 0: ub += t
            else: lb += t
    return lb, ub

def add_scaled(dst, src, w):
    for v, c in src.items():
        nv = dst.get(v, 0) + w * c
        dst[v] = nv

def clean(e):
    return {v: c for v, c in e.items() if c != 0}

cert = {N: {"kind": [[None]*256 for _ in range(3)], "group": [[0]*256 for _ in range(3)], "scale": [[F(1)]*256 for _ in range(3)]} for N in "AB"}
exprs = {N: [None]*4 for N in "AB"}   # exprs[N][l-1][i] = preactivation expression
info = {}

def layer_exprs(N, l):
    Wm = P[f"{N}_W{l}"]; bm = P[f"{N}_b{l}"]
    out = []
    if l == 1:
        for i in range(len(Wm)):
            e = {'c': bm[i]}
            for j in range(16):
                if Wm[i][j] != 0: e[('x', j)] = Wm[i][j]
            out.append(clean(e))
        return out
    kinds = cert[N]["kind"][l-2]; groups = cert[N]["group"][l-2]; scales = cert[N]["scale"][l-2]
    prev = exprs[N][l-2]
    k1 = [j for j in range(256) if kinds[j] == 1]
    k2 = [j for j in range(256) if kinds[j] == 2]
    for i in range(len(Wm)):
        e = {'c': bm[i]}
        row = Wm[i]
        for j in k2:
            w = row[j]
            if w != 0:
                v = ('g', l-1, groups[j])
                e[v] = e.get(v, 0) + w * scales[j]
        for j in k1:
            w = row[j]
            if w != 0:
                add_scaled(e, prev[j], w)
        out.append(clean(e))
    return out

def is_float(fr):
    try:
        return F(float(fr)) == fr
    except OverflowError:
        return False

for l in (1, 2, 3):
    keymap = {}   # canonical key -> group id
    members = defaultdict(list)
    for N in "AB":
        ex = layer_exprs(N, l)
        exprs[N][l-1] = ex
        for i in range(256):
            lb, ub = bounds(ex[i])
            if ub <= 0: cert[N]["kind"][l-1][i] = 0
            elif lb >= 0: cert[N]["kind"][l-1][i] = 1
            else:
                cert[N]["kind"][l-1][i] = 2
                n = sum(abs(c) for c in ex[i].values())
                key = tuple(sorted(((str(v), c / n) for v, c in ex[i].items())))
                if key not in keymap:
                    keymap[key] = len(keymap)
                gid = keymap[key]
                members[gid].append((N, i, n, lb, ub))
    print(f"layer {l}: groups={len(keymap)}", {N: [cert[N]['kind'][l-1].count(k) for k in (0,1,2)] for N in "AB"}, "t=%.1f" % (time.time()-t0))
    assert len(keymap) <= 512
    pat = defaultdict(int)
    for gid, mem in members.items():
        nA = sum(1 for m in mem if m[0] == 'A'); nB = len(mem) - nA
        pat[(nA, nB)] += 1
        # scales: s_i = n_i / n_first * L
        n0 = mem[0][2]
        ratios = [m[2] / n0 for m in mem]
        L = 1
        for r in ratios:
            L = L * r.denominator // gcd(L, r.denominator)
        for m, r in zip(mem, ratios):
            s = r * L
            assert is_float(s) and F(1, 10**12) <= s <= 10**12, (l, gid, s)
            cert[m[0]]["group"][l-1][m[1]] = gid
            cert[m[0]]["scale"][l-1][m[1]] = s
        # define e and U from first member (A before B, index order holds by construction)
        N0, i0 = mem[0][0], mem[0][1]
        s0 = cert[N0]["scale"][l-1][i0]
        e0 = {v: c / s0 for v, c in exprs[N0][l-1][i0].items()}
        lb0, ub0 = bounds(e0)
        U[(l, gid)] = max(F(0), ub0)
        # verify proportionality exactly
        for m in mem[1:]:
            s1 = cert[m[0]]["scale"][l-1][m[1]]
            z1 = exprs[m[0]][l-1][m[1]]
            z0 = exprs[N0][l-1][i0]
            assert set(z1) == set(z0) and all(s0 * z1[v] == s1 * z0[v] for v in z0)
    print("   pattern (nA,nB)->count:", dict(sorted(pat.items())))
    info[l] = {gid: [(m[0], m[1], float(m[3]), float(m[4])) for m in mem] for gid, mem in members.items()}
    # margins
    for N in "AB":
        ex = exprs[N][l-1]
        bb = [bounds(ex[i]) for i in range(256)]
        dead = sorted([(float(bb[i][1]), i) for i in range(256) if cert[N]['kind'][l-1][i] == 0], reverse=True)[:6]
        act = sorted([(float(bb[i][0]), i) for i in range(256) if cert[N]['kind'][l-1][i] == 1])[:6]
        print("   ", N, "dead closest ub:", dead, " active smallest lb:", act)

# output expressions
outs = {}
for N in "AB":
    outs[N] = layer_exprs(N, 4)[0]
diff = dict(outs["A"])
add_scaled(diff, outs["B"], F(-1))
diff = clean(diff)
print("output expr sizes:", len(outs["A"]), len(outs["B"]), "diff nonzero terms:", len(diff))
for v, c in list(diff.items())[:60]:
    extra = ""
    if v != 'c' and v[0] == 'g':
        extra = " U=%.6g members=%s" % (float(U[(v[1], v[2])]), info[v[1]][v[2]])
    print("  ", v, float(c), extra)
pickle.dump({"cert": cert, "U": U, "info": info, "diff": diff, "outs": outs, "exprs": exprs}, open("/work/state.pkl", "wb"))
print("total time %.1f" % (time.time()-t0))
```

> **Reviewer note on this step (code): allowed.** Builds the grader's symbolic certificate in exact arithmetic without evaluating any network at a point.

**Test harness** (ran the program)

~~~~text
layer 1: groups=181 {'A': [4, 12, 240], 'B': [6, 10, 240]} t=0.5
   pattern (nA,nB)->count: {(1, 1): 95, (1, 2): 29, (1, 3): 8, (2, 1): 28, (2, 2): 10, (2, 3): 1, (3, 1): 8, (3, 2): 2}
    A dead closest ub: [(-0.0625, 137), (-0.125, 152), (-0.25, 62), (-2.0, 179)]  active smallest lb: [(0.03125, 47), (0.0625, 9), (0.0625, 134), (0.0625, 148), (0.125, 205), (0.21875, 203)]
    B dead closest ub: [(-0.015625, 120), (-0.0625, 72), (-0.25, 22), (-0.5, 242), (-0.5, 152), (-0.5, 115)]  active smallest lb: [(0.03125, 202), (0.125, 176), (0.25, 17), (0.5, 136), (0.625, 68), (2.0, 69)]
layer 2: groups=304 {'A': [6, 14, 236], 'B': [4, 12, 240]} t=1.8
   pattern (nA,nB)->count: {(0, 1): 86, (0, 2): 13, (0, 3): 5, (1, 0): 89, (1, 1): 63, (1, 2): 12, (1, 3): 2, (2, 0): 14, (2, 1): 17, (2, 2): 1, (3, 0): 1, (3, 1): 1}
    A dead closest ub: [(-0.21875, 25), (-0.265625, 94), (-0.5390625, 223), (-0.609375, 6), (-1.0, 45), (-1.875, 211)]  active smallest lb: [(0.015625, 82), (0.06640625, 135), (0.15625, 172), (0.265625, 120), (0.2890625, 51), (0.3046875, 194)]
    B dead closest ub: [(-0.1796875, 127), (-0.265625, 135), (-0.5, 203), (-1.21875, 206)]  active smallest lb: [(0.04296875, 32), (0.044921875, 5), (0.0625, 160), (0.0625, 184), (0.234375, 169), (0.25, 15)]
layer 3: groups=378 {'A': [9, 7, 240], 'B': [5, 13, 238]} t=4.1
   pattern (nA,nB)->count: {(0, 1): 145, (0, 2): 39, (0, 3): 5, (1, 0): 143, (2, 0): 41, (3, 0): 5}
    A dead closest ub: [(-0.1552734375, 239), (-0.1953125, 211), (-0.30859375, 254), (-0.359375, 123), (-0.5068359375, 109), (-1.125, 78)]  active smallest lb: [(0.03173828125, 209), (0.06396484375, 162), (0.082763671875, 146), (0.25537109375, 249), (1.125, 95), (3.0, 160)]
    B dead closest ub: [(-0.271484375, 233), (-0.93359375, 115), (-1.013671875, 247), (-1.4296875, 1), (-1.828125, 85)]  active smallest lb: [(0.066162109375, 169), (0.125, 52), (0.1358642578125, 58), (0.1396484375, 185), (0.25, 201), (0.513671875, 237)]
output expr sizes: 248 248 diff nonzero terms: 372
   ('g', 3, 1) -31.5  U=218.32 members=[('A', 1, -213.269775390625, 218.3204345703125)]
   ('g', 3, 3) -9.0  U=193.617 members=[('A', 3, -8018.3515625, 6195.7578125), ('A', 32, -250.573486328125, 193.617431640625), ('A', 43, -250.573486328125, 193.617431640625)]
   ('g', 3, 4) -3.375  U=836.839 members=[('A', 4, -919.5712890625, 836.8388671875)]
   ('g', 3, 5) 27.0  U=109.491 members=[('A', 5, -230.9603271484375, 218.9822998046875), ('A', 147, -461.920654296875, 437.964599609375), ('A', 208, -115.48016357421875, 109.49114990234375)]
   ('g', 3, 7) -0.28125  U=3795.79 members=[('A', 7, -3449.626953125, 3795.78515625)]
   ('g', 3, 8) -2.25  U=1086.07 members=[('A', 8, -972.3349609375, 1086.06591796875)]
   ('g', 3, 9) -27.0  U=112.39 members=[('A', 9, -118.80218505859375, 112.390380859375)]
   ('g', 3, 10) 1.96875  U=3733.12 members=[('A', 10, -3248.9765625, 3733.12109375)]
   ('g', 3, 11) -6.75  U=412.986 members=[('A', 11, -494.9765625, 412.98583984375)]
   ('g', 3, 13) 0
... [5361 more characters in messages.jsonl]
~~~~

### Step 4: Claude Fable 5.2

Layer 2 shows many groups present in only one network (≈104 on each side), so plain proportional matching is not the whole story. I need to see how the unmatched A units and B units relate (e.g. same g-part but different affine part, negated direction, etc.).

```python
# WHY: Diagnose the layer-2 mismatch: for unmatched layer-2 groups (only in A or only in B) compare their exact pre-activation expressions (support sizes, cosine of g-coefficient vectors, differences) to find what transformation relates A and B. Weight-only algebra.
import numpy as np, pickle
from fractions import Fraction as F
from collections import defaultdict
S = pickle.load(open("/work/state.pkl", "rb"))
cert, U, info, exprs = S["cert"], S["U"], S["info"], S["exprs"]

l = 2
mem = info[l]
Aonly = [g for g, m in mem.items() if all(t[0] == 'A' for t in m)]
Bonly = [g for g, m in mem.items() if all(t[0] == 'B' for t in m)]
both = [g for g, m in mem.items() if any(t[0] == 'A' for t in m) and any(t[0] == 'B' for t in m)]
print(len(Aonly), len(Bonly), len(both))

# variable index
vars_ = ['c'] + [('x', i) for i in range(16)] + [('g', 1, k) for k in range(181)]
vidx = {v: i for i, v in enumerate(vars_)}
def vec(e):
    v = np.zeros(len(vars_))
    for k, c in e.items():
        v[vidx[k]] = float(c)
    return v
def rep(g):
    N, i = mem[g][0][0], mem[g][0][1]
    return N, i, vec(exprs[N][l-1][i])

RA = [rep(g) for g in Aonly]; RB = [rep(g) for g in Bonly]; RC = [rep(g) for g in both]
def stats(R, name):
    nx = [int(np.count_nonzero(r[2][1:17])) for r in R]
    ng = [int(np.count_nonzero(r[2][17:])) for r in R]
    print(name, "x-nnz: min %d max %d mean %.1f | g-nnz: min %d max %d mean %.1f" % (min(nx), max(nx), np.mean(nx), min(ng), max(ng), np.mean(ng)))
stats(RA, "A-only"); stats(RB, "B-only"); stats(RC, "both")

# cosine between g-parts (cols 17:) of A-only and B-only
GA = np.array([r[2][17:] for r in RA]); GB = np.array([r[2][17:] for r in RB])
GAn = GA / np.linalg.norm(GA, axis=1, keepdims=True); GBn = GB / np.linalg.norm(GB, axis=1, keepdims=True)
C = GAn @ GBn.T
best = np.abs(C).argmax(axis=1)
print("best |cos| of g-parts per A-only group: ", np.round(np.sort(np.abs(C).max(axis=1)), 4))
# full-vector cosine
FA = np.array([r[2] for r in RA]); FB = np.array([r[2] for r in RB])
FAn = FA / np.linalg.norm(FA, axis=1, keepdims=True); FBn = FB / np.linalg.norm(FB, axis=1, keepdims=True)
CF = FAn @ FBn.T
print("best |cos| full per A-only group: ", np.round(np.sort(np.abs(CF).max(axis=1)), 4))
# details for several
for a in range(6):
    b = best[a]
    va = RA[a][2]; vb = RB[b][2]
    # ratio using largest g coef
    j = np.argmax(np.abs(va[17:])) + 17
    r = vb[j] / va[j]
    d = vb - r * va
    print("A unit", RA[a][:2], "B unit", RB[b][:2], "cos_g=%.5f ratio=%.5f" % (C[a, b], r), "diff nnz: const %d x %d g %d" % (int(d[0] != 0), int(np.count_nonzero(d[1:17])), int(np.count_nonzero(d[17:]))))
    nzg = np.nonzero(d[17:])[0]
    print("    diff const %.6g; x-diff: %s" % (d[0], np.round(d[1:17], 4)))
    print("    g-diff idx:", nzg[:20], "vals:", np.round(d[17:][nzg][:20], 5), " (va at those:", np.round(va[17:][nzg][:20], 5), ")")
```

> **Reviewer note on this step (code): allowed.** Cosine comparison of symbolic expression coefficients.

**Test harness** (ran the program)

~~~~text
104 104 96
A-only x-nnz: min 0 max 0 mean 0.0 | g-nnz: min 181 max 181 mean 181.0
B-only x-nnz: min 0 max 0 mean 0.0 | g-nnz: min 181 max 181 mean 181.0
both x-nnz: min 0 max 16 mean 11.7 | g-nnz: min 151 max 181 mean 166.6
best |cos| of g-parts per A-only group:  [0.9985 0.9993 0.9995 0.9996 0.9997 0.9997 0.9998 0.9998 0.9998 0.9999
 0.9999 0.9999 0.9999 0.9999 0.9999 0.9999 0.9999 0.9999 0.9999 0.9999
 0.9999 0.9999 0.9999 0.9999 0.9999 0.9999 0.9999 0.9999 0.9999 0.9999
 0.9999 0.9999 0.9999 1.     1.     1.     1.     1.     1.     1.
 1.     1.     1.     1.     1.     1.     1.     1.     1.     1.
 1.     1.     1.     1.     1.     1.     1.     1.     1.     1.
 1.     1.     1.     1.     1.     1.     1.     1.     1.     1.
 1.     1.     1.     1.     1.     1.     1.     1.     1.     1.
 1.     1.     1.     1.     1.     1.     1.     1.     1.     1.
 1.     1.     1.     1.     1.     1.     1.     1.     1.     1.
 1.     1.     1.     1.    ]
best |cos| full per A-only group:  [0.9991 0.9996 0.9997 0.9998 0.9998 0.9998 0.9999 0.9999 0.9999 0.9999
 0.9999 0.9999 0.9999 0.9999 0.9999 0.9999 0.9999 0.9999 1.     1.
 1.     1.     1.     1.     1.     1.     1.     1.     1.     1.
 1.     1.     1.     1.     1.     1.     1.     1.     1.     1.
 1.     1.     1.     1.     1.     1.     1.     1.     1.     1.
 1.     1.     1.     1.     1.     1.     1.     1.     1.     1.
 1.     1.     1.     1.     1.     1.     1.     1.     1.     1.
 1.     1.     1.     1.     1.     1.     1.     1.     1.     1.
 1.     1.     1.     1.     1.     1.     1.     1.     1.     1.
 1.     1.     1.     1.     1.     1.     1.     1.     1.     1.
 1.     1.     1.     1.    ]
A unit ('A', 2) B unit ('B', 17) cos_g=0.99999 ratio=1.00000 diff nnz: const 0 x 0 g 2
    diff const 0; x-diff: [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
    g-diff idx: [23 63] vals: [-0.04688 -0.09375]  (va at those: [-0.875   -0.71875] )
A unit ('A', 4) B unit ('B', 158) cos_g=0.99996 ratio=2.00000 diff nnz: const 0 x 0 g 2
    diff const 0; x-diff: [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
    g-diff idx: [ 75 177] vals: [-0.375 -0.625]  (va at those: [-1.5625 -1.5   ] )
A unit ('A', 5) B unit ('B', 187) cos_g=0.99992 ratio=0.12500 diff nnz: const 0 x 0 g 2
    diff const 0; x-diff: [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
    g-diff idx: [60 64] vals: [-0.25  -0.125]  (va at those: [-24.5 -16. ] )
A unit ('A', 7) B unit ('B', 3) cos_g=0.99999 ratio=16.00000 diff nnz: const 0 x 0 g 3
    diff const 0; x-diff: [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
    g-diff idx: [48 81 98] vals: [-1.  -0.5 -0.5]  (va at those: [-0.8125  -1.8125  -1.40625] )
A unit ('A', 9) B unit ('B', 121) cos_g=1.00000 ratio=8.00000 diff nnz: const 0 x 0 g 2
    diff const 0; x-diff: [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
    g-diff idx: [57 98] vals: [-0.125 -0.5  ]  (va at those: [-0.57812 -0.71875] )
A unit ('A', 10) B unit ('B', 151) cos_g
... [318 more characters in messages.jsonl]
~~~~

### Step 5: Claude Fable 5.2

The unmatched layer-2 units pair up almost perfectly: B's expression equals a multiple of A's except for 2–4 small coefficient differences on layer-1 g-variables. I need the global picture of these differences (which g's, signs, sizes) to decide whether they are provably harmless or a real functional difference.

```python
# WHY: Characterize the layer-2 coefficient differences between paired A-only and B-only units: which layer-1 groups are involved, signs/sizes, and properties (bounds) of those layer-1 groups and of the layer-2 units. Weight-only algebra + interval bounds.
import numpy as np, pickle
from fractions import Fraction as F
from collections import defaultdict, Counter
S = pickle.load(open("/work/state.pkl", "rb"))
cert, U, info, exprs = S["cert"], S["U"], S["info"], S["exprs"]
l = 2
mem = info[l]
Aonly = [g for g, m in mem.items() if all(t[0] == 'A' for t in m)]
Bonly = [g for g, m in mem.items() if all(t[0] == 'B' for t in m)]
gv = [('g', 1, k) for k in range(181)]
def gvecF(N, i):
    e = exprs[N][l-1][i]
    return [e.get(v, F(0)) for v in gv], e.get('c', F(0))
RA = [(mem[g][0][1],) + gvecF('A', mem[g][0][1]) for g in Aonly]
RB = [(mem[g][0][1],) + gvecF('B', mem[g][0][1]) for g in Bonly]
FA = np.array([[float(c) for c in r[1]] + [float(r[2])] for r in RA]); FB = np.array([[float(c) for c in r[1]] + [float(r[2])] for r in RB])
C = (FA / np.linalg.norm(FA, axis=1, keepdims=True)) @ (FB / np.linalg.norm(FB, axis=1, keepdims=True)).T
pairs = []
usedB = Counter()
colcount = Counter(); signs = Counter(); ndiff = Counter()
rows = []
for a in range(len(RA)):
    b = int(np.argmax(C[a]))
    usedB[b] += 1
    va, ca = RA[a][1], RA[a][2]; vb, cb = RB[b][1], RB[b][2]
    # exact ratio by majority vote over coordinates
    rat = Counter()
    for k in range(181):
        if va[k] != 0: rat[vb[k] / va[k]] += 1
    r, cnt = rat.most_common(1)[0]
    d = {k: vb[k] - r * va[k] for k in range(181) if vb[k] != r * va[k]}
    dc = cb - r * ca
    pairs.append((RA[a][0], RB[b][0], r, d, dc))
    ndiff[len(d)] += 1
    for k, v in d.items():
        colcount[k] += 1
        signs[(v > 0)] += 1
    rows.append((RA[a][0], RB[b][0], float(r), cnt, float(dc), {k: (float(v), float(va[k] * r)) for k, v in d.items()}))
print("B groups used more than once:", [b for b, c in usedB.items() if c > 1], " distinct B used:", len(usedB))
print("number of differing g-coefs per pair:", dict(sorted(ndiff.items())))
print("sign of diff (True=positive):", dict(signs))
print("const diffs nonzero:", sum(1 for p in pairs if p[4] != 0))
print("layer-1 groups involved:", len(colcount), " most common:", colcount.most_common(15))
for r in rows[:25]:
    print(r)
# relative size of diffs d/(r*va)
rel = [float(v) / float(x[1]) if False else None for x in []]
allrel = []
for (ia, ib, r, d, dc) in pairs:
    va = dict(zip(range(181), RA[[t[0] for t in RA].index(ia)][1]))
    for k, v in d.items():
        allrel.append(float(v / (r * va[k])) if va[k] != 0 else np.inf)
print("relative diff d/(r*va): min %.4g max %.4g; sorted sample:" % (min(allrel), max(allrel)), np.round(np.sort(allrel)[::max(1, len(allrel)//30)], 4))
pickle.dump(pairs, open("/work/pairs_l2.pkl", "wb"))
```

> **Reviewer note on this step (code): allowed.** Exact coefficient differences between symbolic expressions.

**Test harness** (ran the program)

~~~~text
B groups used more than once: []  distinct B used: 104
number of differing g-coefs per pair: {2: 28, 3: 41, 4: 35}
sign of diff (True=positive): {False: 319}
const diffs nonzero: 0
layer-1 groups involved: 95  most common: [(10, 8), (89, 7), (179, 7), (146, 7), (22, 7), (97, 7), (55, 7), (99, 7), (60, 6), (98, 6), (114, 6), (83, 6), (136, 6), (36, 6), (100, 6)]
(2, 17, 1.0, 179, 0.0, {23: (-0.046875, -0.875), 63: (-0.09375, -0.71875)})
(4, 158, 2.0, 179, 0.0, {75: (-0.375, -3.125), 177: (-0.625, -3.0)})
(5, 187, 0.125, 179, 0.0, {60: (-0.25, -3.0625), 64: (-0.125, -2.0)})
(7, 3, 16.0, 178, 0.0, {48: (-1.0, -13.0), 81: (-0.5, -29.0), 98: (-0.5, -22.5)})
(9, 121, 8.0, 179, 0.0, {57: (-0.125, -4.625), 98: (-0.5, -5.75)})
(10, 151, 0.015625, 177, 0.0, {16: (-0.0078125, -0.28125), 71: (-0.001953125, -0.015625), 89: (-0.04296875, -0.15625), 112: (-0.140625, -0.296875)})
(16, 60, 0.25, 177, 0.0, {64: (-0.0625, -3.5), 90: (-0.03125, -0.65625), 111: (-0.03125, -0.96875), 144: (-0.0625, -2.625)})
(19, 86, 0.03125, 178, 0.0, {81: (-0.0234375, -0.265625), 149: (-0.0009765625, -0.041015625), 167: (-0.0078125, -0.1796875)})
(22, 63, 0.03125, 177, 0.0, {20: (-0.015625, -0.421875), 43: (-0.03125, -0.171875), 68: (-0.015625, -0.53125), 179: (-0.00048828125, -0.0107421875)})
(24, 128, 0.5, 177, 0.0, {9: (-0.015625, -0.46875), 10: (-0.01171875, -0.07421875), 88: (-0.015625, -0.4453125), 159: (-0.0078125, -0.046875)})
(26, 193, 2.0, 179, 0.0, {35: (-0.0625, -2.8125), 114: (-0.25, -13.25)})
(29, 46, 1.0, 178, 0.0, {109: (-1.375, -3.5), 146: (-0.03125, -1.59375), 179: (-0.0234375, -0.3515625)})
(32, 113, 0.0625, 177, 0.0, {19: (-0.015625, -0.140625), 32: (-0.03125, -0.4375), 98: (-0.03125, -0.640625), 180: (-0.03125, -0.265625)})
(34, 176, 0.25, 179, 0.0, {66: (-0.0625, -0.84375), 174: (-0.03125, -0.625)})
(35, 253, 0.25, 178, 0.0, {83: (-0.6875, -1.8125), 92: (-0.875, -6.75), 136: (-2.75, -7.0)})
(39, 212, 16.0, 177, 0.0, {22: (-2.0, -13.0), 66: (-1.0, -35.0), 126: (-1.0, -57.0), 179: (-0.0625, -0.484375)})
(40, 218, 0.03125, 178, 0.0, {36: (-0.0234375, -0.17578125), 41: (-0.015625, -0.40625), 75: (-0.015625, -0.859375)})
(46, 109, 4.0, 177, 0.0, {10: (-0.03125, -1.3125), 22: (-0.0625, -1.4375), 68: (-0.4375, -1.0), 179: (-0.015625, -0.1015625)})
(47, 39, 4.0, 178, 0.0, {1: (-0.5, -8.0), 56: (-1.0, -52.0), 101: (-0.5, -16.5)})
(48, 49, 8.0, 178, 0.0, {100: (-7.0, -27.0), 172: (-0.0625, -0.59375), 179: (-0.015625, -0.734375)})
(49, 249, 0.03125, 177, 0.0, {2: (-0.03515625, -0.07421875), 76: (-0.00390625, -0.16015625), 92: (-0.0234375, -0.1796875), 172: (-0.00048828125, -0.01318359375)})
(52, 182, 0.25, 178, 0.0, {28: (-0.015625, -0.6875), 89: (-0.0234375, -0.3828125), 167: (-0.015625, -0.390625)})
(56, 245, 0.125, 177, 0.0, {15: (-0.09375, -0.84375), 91: (-0.25, -1.40625), 98: (-0.125, -0.84375), 111: (-0.03125, -1.6875)})
(57, 82, 2.0, 178, 0.0, {41: (-0.5, -10.0), 89: (-0.25, -11.25), 141: (-1.0, -18.0)})
(59, 93, 0.0625, 179, 0.0, {6: (-0.015625, -0.25), 40: (-0.01
... [384 more characters in messages.jsonl]
~~~~

### Step 6: Claude Fable 5.2

All 319 differences have the same character: B makes an already-negative coefficient more negative (by 1.7%–50%). Let me look at the sign structure and bounds of these "perturbed" layer-2 units and of the layer-1 groups involved, to understand whether the perturbation can be provably irrelevant.

```python
# WHY: Inspect the structure of the perturbed layer-2 units (sign pattern of g-coefficients, constants, interval bounds) and compare with the matched units; also look at raw W2 sparsity/sign patterns. Weight-only algebra + interval bounds.
import numpy as np, pickle
from fractions import Fraction as F
from collections import defaultdict, Counter
S = pickle.load(open("/work/state.pkl", "rb"))
cert, U, info, exprs = S["cert"], S["U"], S["info"], S["exprs"]
pairs = pickle.load(open("/work/pairs_l2.pkl", "rb"))
l = 2
mem = info[l]
gv = [('g', 1, k) for k in range(181)]
def describe(N, i):
    e = exprs[N][l-1][i]
    cs = [e.get(v, F(0)) for v in gv]
    pos = [(float(c), k) for k, c in enumerate(cs) if c > 0]
    neg = [(float(c), k) for k, c in enumerate(cs) if c < 0]
    nx = sum(1 for v in e if v != 'c' and v[0] == 'x')
    ubc = sum(float(c) * float(U[(1, k)]) for c, k in pos); lbc = sum(float(c) * float(U[(1, k)]) for c, k in neg)
    return dict(const=float(e.get('c', 0)), npos=len(pos), nneg=len(neg), nx=nx, pos_sum_u=ubc, neg_sum_u=lbc, toppos=sorted(pos, reverse=True)[:4])
print("== perturbed pairs (A unit, B unit) ==")
for (ia, ib, r, d, dc) in pairs[:12]:
    da = describe('A', ia)
    print("A", ia, "kind", cert['A']['kind'][1][ia], da)
    print("     perturbed ks:", {k: float(v) for k, v in d.items()}, "U of those:", [float(U[(1, k)]) for k in d])
print("== matched groups sample ==")
both = [g for g, m in mem.items() if any(t[0] == 'A' for t in m) and any(t[0] == 'B' for t in m)]
for g in both[:8]:
    N, i = mem[g][0][0], mem[g][0][1]
    print(N, i, describe(N, i))
# global stats
st = Counter()
for (ia, ib, r, d, dc) in pairs:
    da = describe('A', ia)
    st[("npos", da['npos'])] += 1
print(sorted(st.items()))
st2 = Counter()
for g in both:
    N, i = mem[g][0][0], mem[g][0][1]
    da = describe(N, i)
    st2[(da['npos'] > 0, da['nneg'] > 0, da['nx'] > 0)] += 1
print("matched: (haspos, hasneg, hasx) ->", dict(st2))
# U values of layer-1 groups
Us = np.array([float(U[(1, k)]) for k in range(181)])
print("layer-1 U: min %.4g max %.4g" % (Us.min(), Us.max()), np.round(np.sort(Us)[:20], 4))
# kinds of stable layer-2 units and their expression structure
for N in "AB":
    for i in range(256):
        if cert[N]['kind'][1][i] != 2:
            da = describe(N, i)
            print(N, i, "kind", cert[N]['kind'][1][i], {k: (round(v, 4) if isinstance(v, float) else v) for k, v in da.items() if k != 'toppos'})
```

> **Reviewer note on this step (code): allowed.** Sign structure and interval bounds of the expressions.

**Test harness** (ran the program)

~~~~text
== perturbed pairs (A unit, B unit) ==
A 2 kind 2 {'const': 20.0390625, 'npos': 0, 'nneg': 181, 'nx': 0, 'pos_sum_u': 0, 'neg_sum_u': -491.814453125, 'toppos': []}
     perturbed ks: {23: -0.046875, 63: -0.09375} U of those: [4.375, 2.3125]
A 4 kind 2 {'const': 36.953125, 'npos': 0, 'nneg': 181, 'nx': 0, 'pos_sum_u': 0, 'neg_sum_u': -920.001953125, 'toppos': []}
     perturbed ks: {75: -0.375, 177: -0.625} U of those: [2.125, 2.1875]
A 5 kind 2 {'const': 153.6875, 'npos': 0, 'nneg': 181, 'nx': 0, 'pos_sum_u': 0, 'neg_sum_u': -3802.4140625, 'toppos': []}
     perturbed ks: {60: -0.25, 64: -0.125} U of those: [0.84375, 0.71875]
A 7 kind 2 {'const': 18.796875, 'npos': 0, 'nneg': 181, 'nx': 0, 'pos_sum_u': 0, 'neg_sum_u': -460.607421875, 'toppos': []}
     perturbed ks: {48: -1.0, 81: -0.5, 98: -0.5} U of those: [1.8125, 2.75, 2.15625]
A 9 kind 2 {'const': 18.6796875, 'npos': 0, 'nneg': 181, 'nx': 0, 'pos_sum_u': 0, 'neg_sum_u': -482.2978515625, 'toppos': []}
     perturbed ks: {57: -0.125, 98: -0.5} U of those: [4.6875, 2.15625]
A 10 kind 2 {'const': 317.25, 'npos': 0, 'nneg': 181, 'nx': 0, 'pos_sum_u': 0, 'neg_sum_u': -7750.4375, 'toppos': []}
     perturbed ks: {16: -0.0078125, 71: -0.001953125, 89: -0.04296875, 112: -0.140625} U of those: [1.96875, 12.75, 5.5, 0.9375]
A 16 kind 2 {'const': 75.125, 'npos': 0, 'nneg': 181, 'nx': 0, 'pos_sum_u': 0, 'neg_sum_u': -1909.86328125, 'toppos': []}
     perturbed ks: {64: -0.0625, 90: -0.03125, 111: -0.03125, 144: -0.0625} U of those: [0.71875, 2.21875, 2.15625, 1.25]
A 19 kind 2 {'const': 165.625, 'npos': 0, 'nneg': 181, 'nx': 0, 'pos_sum_u': 0, 'neg_sum_u': -3962.0859375, 'toppos': []}
     perturbed ks: {81: -0.0234375, 149: -0.0009765625, 167: -0.0078125} U of those: [2.75, 15.5, 1.5625]
A 22 kind 2 {'const': 316.25, 'npos': 0, 'nneg': 181, 'nx': 0, 'pos_sum_u': 0, 'neg_sum_u': -7725.03125, 'toppos': []}
     perturbed ks: {20: -0.015625, 43: -0.03125, 68: -0.015625, 179: -0.00048828125} U of those: [4.0, 5.25, 1.34375, 52.0]
A 24 kind 2 {'const': 9.625, 'npos': 0, 'nneg': 181, 'nx': 0, 'pos_sum_u': 0, 'neg_sum_u': -234.35009765625, 'toppos': []}
     perturbed ks: {9: -0.015625, 10: -0.01171875, 88: -0.015625, 159: -0.0078125} U of those: [0.953125, 4.25, 1.78125, 8.5]
A 26 kind 2 {'const': 40.953125, 'npos': 0, 'nneg': 181, 'nx': 0, 'pos_sum_u': 0, 'neg_sum_u': -968.779296875, 'toppos': []}
     perturbed ks: {35: -0.0625, 114: -0.25} U of those: [3.75, 1.1875]
A 29 kind 2 {'const': 150.0625, 'npos': 0, 'nneg': 181, 'nx': 0, 'pos_sum_u': 0, 'neg_sum_u': -3716.578125, 'toppos': []}
     perturbed ks: {109: -1.375, 146: -0.03125, 179: -0.0234375} U of those: [4.375, 15.5, 52.0]
== matched groups sample ==
A 1 {'const': 0.078125, 'npos': 77, 'nneg': 80, 'nx': 16, 'pos_sum_u': 55.3671875, 'neg_sum_u': -51.40625, 'toppos': [(1.0, 176), (1.0, 151), (1.0, 121), (1.0, 115)]}
A 3 {'const': -1.875, 'npos': 81, 'nneg': 85, 'nx': 16, 'pos_sum_u': 103.3046875, 'neg_sum_u': -103.5546875, 'toppos': [(2.0, 144), (2.0
... [5070 more characters in messages.jsonl]
~~~~

### Step 7: Claude Fable 5.2

The perturbed units all have the form z = c − Σ a_k·g_k (all coefficients negative, c > 0): "bump" units that can only be active where all layer-1 ReLUs are small. They can never be kind 0/1 under the grader's bounds, so paired-but-perturbed units can't be certified equal. Two checks now: (1) if I force-pair these units, does everything else (layer 3, output) match exactly — i.e. are these perturbations the only difference? (2) by LP over the box, which of these units can be active at all?

```python
# WHY: (1) What-if analysis: force the perturbed layer-2 pairs into shared groups and check whether layer 3 and the outputs then match exactly (to learn whether the 319 perturbed coefficients are the ONLY algebraic difference). (2) Exact LP over the box: maximum pre-activation of each all-negative "bump" layer-2 unit (concave function of x) to learn which can ever be active. Weight algebra + LP bounding analysis; no network evaluation.
import numpy as np, pickle, time
from fractions import Fraction as F
from collections import defaultdict, Counter
from math import gcd
from scipy.optimize import linprog
t0 = time.time()
S = pickle.load(open("/work/state.pkl", "rb"))
cert, U, info, exprs = S["cert"], S["U"], S["info"], S["exprs"]
pairs = pickle.load(open("/work/pairs_l2.pkl", "rb"))

def toF(a):
    a = np.asarray(a, dtype=np.float64)
    return [[F(float(v)) for v in row] for row in a.reshape(a.shape[0], -1)]
P = {}
for N in "AB":
    for l in (1, 2, 3, 4):
        P[f"{N}_W{l}"] = toF(W[f"{N}_W{l}"])
        P[f"{N}_b{l}"] = [F(float(v)) for v in np.asarray(W[f"{N}_b{l}"]).ravel()]

def bounds(e):
    lb = ub = e.get('c', F(0))
    for v, c in e.items():
        if v == 'c': continue
        if v[0] == 'x':
            a = abs(c); lb -= a; ub += a
        else:
            t = c * U[(v[1], v[2])]
            if t > 0: ub += t
            else: lb += t
    return lb, ub
def clean(e): return {v: c for v, c in e.items() if c != 0}
def layer_exprs(N, l):
    Wm = P[f"{N}_W{l}"]; bm = P[f"{N}_b{l}"]
    kinds = cert[N]["kind"][l-2]; groups = cert[N]["group"][l-2]; scales = cert[N]["scale"][l-2]
    prev = exprs[N][l-2]
    k1 = [j for j in range(256) if kinds[j] == 1]; k2 = [j for j in range(256) if kinds[j] == 2]
    out = []
    for i in range(len(Wm)):
        e = {'c': bm[i]}; row = Wm[i]
        for j in k2:
            w = row[j]
            if w != 0:
                v = ('g', l-1, groups[j]); e[v] = e.get(v, 0) + w * scales[j]
        for j in k1:
            w = row[j]
            if w != 0:
                for v, c in prev[j].items(): e[v] = e.get(v, 0) + w * c
        out.append(clean(e))
    return out

# ---- (1) force pairing at layer 2
mem2 = info[2]
grpA = cert['A']['group'][1]; grpB = cert['B']['group'][1]; scA = cert['A']['scale'][1]; scB = cert['B']['scale'][1]
forced = 0
for (ia, ib, r, d, dc) in pairs:
    ga = grpA[ia]; gb = grpB[ib]
    sA = scA[ia]; sBrep = scB[ib]
    for i in range(256):
        if cert['B']['kind'][1][i] == 2 and grpB[i] == gb:
            scB[i] = r * sA * (scB[i] / sBrep) if i != ib else None
    scB[ib] = r * sA
    for i in range(256):
        if cert['B']['kind'][1][i] == 2 and grpB[i] == gb:
            grpB[i] = ga; forced += 1
print("forced B units:", forced)
# redo layer 3 grouping
l = 3
keymap = {}; members = defaultdict(list)
for N in "AB":
    ex = layer_exprs(N, l); exprs[N][l-1] = ex
    for i in range(256):
        lb, ub = bounds(ex[i])
        if ub <= 0: cert[N]["kind"][l-1][i] = 0
        elif lb >= 0: cert[N]["kind"][l-1][i] = 1
        else:
            cert[N]["kind"][l-1][i] = 2
            n = sum(abs(c) for c in ex[i].values())
            key = tuple(sorted(((str(v), c / n) for v, c in ex[i].items())))
            if key not in keymap: keymap[key] = len(keymap)
            members[keymap[key]].append((N, i, n))
pat = Counter()
for gid, mem in members.items():
    nA = sum(1 for m in mem if m[0] == 'A'); pat[(nA, len(mem) - nA)] += 1
    n0 = mem[0][2]; ratios = [m[2] / n0 for m in mem]; L = 1
    for r_ in ratios: L = L * r_.denominator // gcd(L, r_.denominator)
    for m, r_ in zip(mem, ratios):
        cert[m[0]]["group"][l-1][m[1]] = gid; cert[m[0]]["scale"][l-1][m[1]] = r_ * L
    N0, i0 = mem[0][0], mem[0][1]; s0 = cert[N0]["scale"][l-1][i0]
    U[(l, gid)] = max(F(0), bounds({v: c / s0 for v, c in exprs[N0][l-1][i0].items()})[1])
print("WHAT-IF layer 3: groups", len(keymap), {N: [cert[N]['kind'][2].count(k) for k in (0, 1, 2)] for N in "AB"}, "pattern:", dict(sorted(pat.items())))
outs = {N: layer_exprs(N, 4)[0] for N in "AB"}
diff = dict(outs['A'])
for v, c in outs['B'].items(): diff[v] = diff.get(v, 0) - c
diff = clean(diff)
print("WHAT-IF output diff nonzero terms:", len(diff), [(v, float(c)) for v, c in list(diff.items())[:20]])
pickle.dump({"cert": cert, "U": U, "exprs": exprs, "members3": dict(members)}, open("/work/state_whatif.pkl", "wb"))
print("t=%.1f" % (time.time() - t0))

# ---- (2) LP: max over box of bump units z = c - sum a_k relu(e_k(x))
S0 = pickle.load(open("/work/state.pkl", "rb"))
ex1 = S0["exprs"]; cert0 = S0["cert"]; info1 = S0["info"][1]
# canonical e[1,k] = z/s of first member
E1w = np.zeros((181, 16)); E1b = np.zeros(181)
for k in range(181):
    N0, i0 = info1[k][0][0], info1[k][0][1]
    s0 = cert0[N0]["scale"][0][i0]
    e = ex1[N0][0][i0]
    for v, c in e.items():
        if v == 'c': E1b[k] = float(c / s0)
        else: E1w[k, v[1]] = float(c / s0)
np.savez("/work/layer1_canon.npz", E1w=E1w, E1b=E1b)
gv = [('g', 1, k) for k in range(181)]
def lp_max(coefs, const):
    # maximize const + sum_k coefs[k]*relu(e_k(x)), coefs<=0 -> concave; LP exact
    a = -np.asarray(coefs)   # a>=0
    cobj = np.concatenate([np.zeros(16), a])     # minimize sum a_k t_k
    A_ub = np.hstack([E1w, -np.eye(181)]); b_ub = -E1b
    bnds = [(-1, 1)] * 16 + [(0, None)] * 181
    res = linprog(cobj, A_ub=A_ub, b_ub=b_ub, bounds=bnds, method="highs")
    return const - res.fun, res.x[:16], res
results = {}
for N in "AB":
    for i in range(256):
        if cert0[N]['kind'][1][i] != 2: continue
        e = S0["exprs"][N][1][i]
        cs = [float(e.get(v, 0)) for v in gv]
        if max(cs) <= 0 and not any(v != 'c' and v[0] == 'x' for v in e):
            val, xopt, res = lp_max(cs, float(e.get('c', 0)))
            results[(N, i)] = (val, float(e.get('c', 0)), xopt)
vals = sorted([(v[0] / v[1], k) for k, v in results.items()], reverse=True)
print("bump units:", len(results), " alive (max preact > 0):", sum(1 for v in results.values() if v[0] > 1e-9))
print("top max-preact/const ratios:", [(round(a, 4), k) for a, k in vals[:30]])
print("bottom:", [(round(a, 4), k) for a, k in vals[-5:]])
pickle.dump(results, open("/work/bump_lp.pkl", "wb"))
print("t=%.1f" % (time.time() - t0))
```

> **Reviewer note on this step (code): allowed.** A what-if symbolic regrouping plus an exact LP over the full box.

**Test harness** (ran the program)

~~~~text
forced B units: 127
WHAT-IF layer 3: groups 189 {'A': [9, 7, 240], 'B': [5, 13, 238]} pattern: {(1, 1): 109, (1, 2): 30, (1, 3): 4, (2, 1): 31, (2, 2): 9, (2, 3): 1, (3, 1): 5}
WHAT-IF output diff nonzero terms: 0 []
t=2.8
bump units: 302  alive (max preact > 0): 268
top max-preact/const ratios: [(0.1523, ('B', 45)), (0.1523, ('A', 218)), (0.1523, ('A', 158)), (0.1522, ('A', 237)), (0.1522, ('B', 148)), (0.1522, ('A', 119)), (0.1517, ('B', 76)), (0.1517, ('A', 121)), (0.1511, ('A', 16)), (0.1511, ('B', 60)), (0.151, ('A', 113)), (0.151, ('B', 205)), (0.151, ('B', 218)), (0.151, ('A', 40)), (0.1507, ('B', 10)), (0.1507, ('A', 226)), (0.1507, ('B', 88)), (0.1487, ('B', 196)), (0.1487, ('A', 60)), (0.1477, ('B', 163)), (0.1477, ('B', 141)), (0.1477, ('A', 67)), (0.1469, ('A', 69)), (0.1469, ('B', 21)), (0.1468, ('B', 173)), (0.1468, ('A', 166)), (0.1466, ('B', 193)), (0.1466, ('A', 26)), (0.1465, ('B', 114)), (0.1465, ('A', 185))]
bottom: [(-0.9207, ('A', 174)), (-0.9374, ('B', 140)), (-0.9374, ('A', 17)), (-0.9685, ('B', 36)), (-0.9685, ('A', 96))]
t=6.7

[passes left 50 of 50; replies left 83 of 90; tool time used 19 s of 3600 s]
~~~~

### Step 8: Claude Fable 5.2

Important: with the perturbed pairs force-identified, everything else (layer 3 and the output) matches exactly, so the 319 perturbed coefficients are the *only* algebraic difference. And most bump units are alive somewhere in the box. Next question: within a bump unit's active region, can a perturbed g_k be active at the same time? An LP per (pair, k) answers this exactly.

```python
# WHY: For each perturbed pair and each perturbed layer-1 group k, solve the exact LP "maximize the A bump unit's pre-activation over the part of the box where e_k(x) >= 0". If this max is <= 0 the perturbation can never matter; if > 0 the two units really differ somewhere. Also show the raw weights behind one perturbation. LP bounding analysis over the domain; no network evaluation.
import numpy as np, pickle, time
from fractions import Fraction as F
from scipy.optimize import linprog
t0 = time.time()
S0 = pickle.load(open("/work/state.pkl", "rb"))
cert0, info, exprs = S0["cert"], S0["info"], S0["exprs"]
pairs = pickle.load(open("/work/pairs_l2.pkl", "rb"))
L1 = np.load("/work/layer1_canon.npz"); E1w, E1b = L1["E1w"], L1["E1b"]
gv = [('g', 1, k) for k in range(181)]
A_ub0 = np.hstack([E1w, -np.eye(181)]); b_ub0 = -E1b
bnds = [(-1, 1)] * 16 + [(0, None)] * 181
def lp_max(a, const, extra_rows=None, extra_rhs=None):
    cobj = np.concatenate([np.zeros(16), a])
    A_ub, b_ub = A_ub0, b_ub0
    if extra_rows is not None:
        A_ub = np.vstack([A_ub0, extra_rows]); b_ub = np.concatenate([b_ub0, extra_rhs])
    res = linprog(cobj, A_ub=A_ub, b_ub=b_ub, bounds=bnds, method="highs")
    if res.status != 0: return None, None
    return const - res.fun, res.x
rows = []
for (ia, ib, r, d, dc) in pairs:
    e = exprs['A'][1][ia]
    a = -np.array([float(e.get(v, 0)) for v in gv]); c = float(e['c'])
    v0, x0 = lp_max(a, c)
    for k, dk in d.items():
        # constraint e_k(x) >= 0  ->  -w_k x <= b_k
        row = np.zeros((1, 16 + 181)); row[0, :16] = -E1w[k]
        vk, xk = lp_max(a, c, row, np.array([E1b[k]]))
        rows.append((ia, ib, k, float(-dk / r), c, v0, vk))
alive = [t for t in rows if t[6] is not None and t[6] > 1e-7]
print("perturbations:", len(rows), " with bump unit alive at all:", sum(1 for t in rows if t[5] > 1e-7), " with (unit active & e_k>=0) feasible with positive preact:", len(alive))
for t in sorted(alive, key=lambda t: -t[6])[:40]:
    print("  A unit %d / B unit %d, k=%d, delta=%.5g, c=%.5g, max z=%.5g, max z s.t. e_k>=0: %.6g" % t)
print("infeasible e_k>=0 count:", sum(1 for t in rows if t[6] is None))
neg = sorted([t[6] for t in rows if t[6] is not None and t[6] <= 1e-7], reverse=True)
print("largest non-positive values (max z s.t. e_k>=0):", np.round(neg[:15], 5))
print("ratio (max z s.t. e_k>=0)/c, sorted desc:", np.round(sorted([t[6] / t[4] for t in rows if t[6] is not None], reverse=True)[:40], 5))
pickle.dump(rows, open("/work/pert_lp.pkl", "wb"))
# raw weights behind one perturbation: pair A2/B17, k=23
k = 23
print("group 23 members (N, unit, lb, ub):", info[1][k])
for (N, i, lb, ub) in info[1][k]:
    u2 = 2 if N == 'A' else 17
    print("   ", N, i, "scale", float(cert0[N]['scale'][0][i]), "W2[%d,%d]=" % (u2, i), float(np.asarray(W[f"{N}_W2"])[u2, i]))
print("t=%.1f" % (time.time() - t0))
```

> **Reviewer note on this step (code): allowed.** LP over a weight-defined subregion of the box; no point evaluation.

**Test harness** (ran the program)

~~~~text
perturbations: 319  with bump unit alive at all: 319  with (unit active & e_k>=0) feasible with positive preact: 319
  A unit 60 / B unit 196, k=97, delta=0.5, c=338.62, max z=50.357, max z s.t. e_k>=0: 48.2359
  A unit 60 / B unit 196, k=40, delta=0.25, c=338.62, max z=50.357, max z s.t. e_k>=0: 47.9734
  A unit 60 / B unit 196, k=84, delta=0.75, c=338.62, max z=50.357, max z s.t. e_k>=0: 47.2734
  A unit 197 / B unit 229, k=146, delta=0.3125, c=321.25, max z=47.061, max z s.t. e_k>=0: 43.975
  A unit 164 / B unit 102, k=172, delta=0.0625, c=291.12, max z=42.302, max z s.t. e_k>=0: 41.8095
  A unit 40 / B unit 218, k=36, delta=0.75, c=280.25, max z=42.319, max z s.t. e_k>=0: 41.4357
  A unit 109 / B unit 55, k=76, delta=0.25, c=303, max z=41.644, max z s.t. e_k>=0: 41.1898
  A unit 109 / B unit 55, k=32, delta=1, c=303, max z=41.644, max z s.t. e_k>=0: 40.231
  A unit 232 / B unit 115, k=155, delta=9, c=310.12, max z=41.499, max z s.t. e_k>=0: 39.764
  A unit 131 / B unit 224, k=36, delta=0.375, c=328.88, max z=40.757, max z s.t. e_k>=0: 39.6598
  A unit 170 / B unit 126, k=97, delta=0.5, c=317.62, max z=41.306, max z s.t. e_k>=0: 39.2613
  A unit 219 / B unit 89, k=89, delta=0.5, c=295, max z=39.345, max z s.t. e_k>=0: 39.0031
  A unit 116 / B unit 96, k=120, delta=0.125, c=288.25, max z=39.655, max z s.t. e_k>=0: 38.8317
  A unit 197 / B unit 229, k=78, delta=0.5, c=321.25, max z=47.061, max z s.t. e_k>=0: 38.2487
  A unit 197 / B unit 229, k=35, delta=0.5, c=321.25, max z=47.061, max z s.t. e_k>=0: 38.2266
  A unit 190 / B unit 215, k=20, delta=0.25, c=307.5, max z=40.244, max z s.t. e_k>=0: 37.9984
  A unit 116 / B unit 96, k=16, delta=0.5, c=288.25, max z=39.655, max z s.t. e_k>=0: 37.9529
  A unit 232 / B unit 115, k=15, delta=1, c=310.12, max z=41.499, max z s.t. e_k>=0: 37.7347
  A unit 40 / B unit 218, k=75, delta=0.5, c=280.25, max z=42.319, max z s.t. e_k>=0: 37.5896
  A unit 10 / B unit 151, k=16, delta=0.5, c=317.25, max z=38.05, max z s.t. e_k>=0: 37.4794
  A unit 164 / B unit 102, k=177, delta=0.5, c=291.12, max z=42.302, max z s.t. e_k>=0: 36.8692
  A unit 109 / B unit 55, k=55, delta=0.5, c=303, max z=41.644, max z s.t. e_k>=0: 36.8053
  A unit 22 / B unit 63, k=20, delta=0.5, c=316.25, max z=37.047, max z s.t. e_k>=0: 36.4692
  A unit 131 / B unit 224, k=100, delta=1, c=328.88, max z=40.757, max z s.t. e_k>=0: 36.2787
  A unit 22 / B unit 63, k=43, delta=1, c=316.25, max z=37.047, max z s.t. e_k>=0: 36.105
  A unit 10 / B unit 151, k=89, delta=2.75, c=317.25, max z=38.05, max z s.t. e_k>=0: 35.5546
  A unit 35 / B unit 253, k=92, delta=3.5, c=317.88, max z=40.55, max z s.t. e_k>=0: 34.6377
  A unit 190 / B unit 215, k=15, delta=1.5, c=307.5, max z=40.244, max z s.t. e_k>=0: 34.2303
  A unit 170 / B unit 126, k=42, delta=0.5, c=317.62, max z=41.306, max z s.t. e_k>=0: 33.5276
  A unit 10 / B unit 151, k=71, delta=0.125, c=317.25, max z=38.05, max z s.t. e_k>=0: 33.4037
  A unit 40 / B unit 218, k=41, delta=0.5, c=280.25, max z=4
... [1569 more characters in messages.jsonl]
~~~~

### Step 9: Claude Fable 5.2

Every one of the 319 perturbations can matter: each bump unit has a region where it is active while a perturbed g_k is positive. So A and B genuinely differ inside the (tiny) region where bump units switch on. This points to case D; I now need an actual witness with |y_A − y_B| > 1. I'll build LP witnesses (points deep in the bump region where a perturbed pair's difference is maximal) and then test them with EXECUTE.

```python
# WHY: Build candidate counterexample points purely from weight-derived LPs over the box: (1) the point maximizing the summed normalized pre-activations of all bump units; (2) for each perturbed pair, the point maximizing the exact layer-2 difference min(z_A, sum_k delta_k*g_k) (LP per subset of perturbed k's). Rank by a crude downstream gain bound. Save the top candidates for EXECUTE. No network evaluation in code.
import numpy as np, pickle, time, itertools
from scipy.optimize import linprog
t0 = time.time()
S0 = pickle.load(open("/work/state.pkl", "rb"))
cert0, info, exprs = S0["cert"], S0["info"], S0["exprs"]
pairs = pickle.load(open("/work/pairs_l2.pkl", "rb"))
bump = pickle.load(open("/work/bump_lp.pkl", "rb"))
L1 = np.load("/work/layer1_canon.npz"); E1w, E1b = L1["E1w"], L1["E1b"]
gv = [('g', 1, k) for k in range(181)]
W3A = np.asarray(W["A_W3"]); W4A = np.asarray(W["A_W4"]).ravel()
kind3A = np.array(cert0['A']['kind'][2])
nT = 181
bnds = [(-1, 1)] * 16 + [(0, None)] * nT
A_relu = np.hstack([E1w, -np.eye(nT)]); b_relu = -E1b

# (1) center point: maximize sum_j z_j/c_j over alive A bump units
wsum = np.zeros(nT); cnt = 0
for (N, i), (val, c, xo) in bump.items():
    if N == 'A' and val > 1e-7:
        e = exprs['A'][1][i]
        wsum += -np.array([float(e.get(v, 0)) for v in gv]) / c; cnt += 1
res = linprog(np.concatenate([np.zeros(16), wsum]), A_ub=A_relu, b_ub=b_relu, bounds=bnds, method="highs")
xc = res.x[:16]
print("center LP: units", cnt, "objective sum z/c = %.4f (avg %.4f)" % (cnt - res.fun, 1 - res.fun / cnt))
print("xc =", np.round(xc, 4))

# (2) per perturbed pair: maximize t s.t. t <= z_A(x), t <= sum_{k in S} delta_k e_k(x)
cands = []
for (ia, ib, r, d, dc) in pairs:
    e = exprs['A'][1][ia]
    a = -np.array([float(e.get(v, 0)) for v in gv]); c = float(e['c'])
    ks = list(d.keys()); dl = {k: float(-d[k] / r) for k in ks}
    best = (-1, None, None)
    for m in range(1, len(ks) + 1):
        for Sset in itertools.combinations(ks, m):
            # vars: x(16), tau(181), t
            cobj = np.zeros(16 + nT + 1); cobj[-1] = -1
            A1 = np.hstack([A_relu, np.zeros((nT, 1))])
            row1 = np.zeros(16 + nT + 1); row1[16:16 + nT] = a; row1[-1] = 1      # t + sum a tau <= c
            row2 = np.zeros(16 + nT + 1); row2[-1] = 1
            rhs2 = 0.0
            for k in Sset:
                row2[:16] -= dl[k] * E1w[k]; rhs2 += dl[k] * E1b[k]              # t - sum dl e_k(x) <= 0
            A_ub = np.vstack([A1, row1, row2]); b_ub = np.concatenate([b_relu, [c, rhs2]])
            rr = linprog(cobj, A_ub=A_ub, b_ub=b_ub, bounds=bnds + [(None, None)], method="highs")
            if rr.status == 0 and -rr.fun > best[0]:
                best = (-rr.fun, rr.x[:16].copy(), Sset)
    gain = float(np.sum(np.abs(W4A) * np.abs(W3A[:, ia]) * (kind3A != 0)))
    cands.append((best[0] * gain, best[0], gain, c, ia, ib, best[2], best[1]))
cands.sort(key=lambda t: -t[0])
print("top candidates (potential, Delta*, gain, c, A unit, B unit, S):")
for t in cands[:20]:
    print("   %.4g  Delta=%.5g gain=%.5g c=%.5g  A%d/B%d S=%s" % (t[0], t[1], t[2], t[3], t[4], t[5], t[6]))
print("Delta*/c distribution:", np.round(np.sort([t[1] / t[3] for t in cands])[::8], 4))
pts = [xc] + [t[7] for t in cands[:7]]
pts = np.clip(np.array(pts, dtype=np.float64), -1.0, 1.0)
np.save("/work/pts1.npy", pts)
pickle.dump(cands, open("/work/cands.pkl", "wb"))
print("saved", pts.shape, "max|x|", np.abs(pts).max(), " pairwise dist to xc:", np.round(np.linalg.norm(pts - pts[0], axis=1), 3))
print("t=%.1f" % (time.time() - t0))
```

> **Reviewer note on this step (code): allowed.** Candidate points are LP witnesses, and the ranking 'gain' is computed from weights only.

**Test harness** (ran the program)

~~~~text
center LP: units 130 objective sum z/c = 13.3068 (avg 0.1024)
xc = [-0.0951 -0.123   0.3405  0.2497  0.6868 -0.296   0.466  -0.2144 -0.067
  0.1307  0.1114  0.2516 -0.1804  0.1532 -0.1195 -0.0022]
top candidates (potential, Delta*, gain, c, A unit, B unit, S):
   32.98  Delta=2.0745 gain=15.897 c=310.12  A232/B115 S=(155,)
   32.66  Delta=2.0825 gain=15.681 c=317.25  A10/B151 S=(16, 89)
   30.98  Delta=0.03033 gain=1021.3 c=4.4688  A107/B24 S=(41,)
   28.55  Delta=0.83451 gain=34.215 c=145.12  A49/B249 S=(2, 92)
   25.56  Delta=0.81227 gain=31.473 c=150.06  A29/B46 S=(109,)
   25.5  Delta=0.4176 gain=61.057 c=76.656  A124/B98 S=(167,)
   22.68  Delta=0.7167 gain=31.644 c=159.44  A154/B30 S=(42,)
   21.41  Delta=1.3089 gain=16.359 c=280.25  A40/B218 S=(36,)
   21.01  Delta=0.16946 gain=123.96 c=40  A216/B16 S=(55,)
   20.95  Delta=0.16534 gain=126.71 c=36.953  A4/B158 S=(75, 177)
   20.58  Delta=0.60424 gain=34.066 c=163.38  A198/B62 S=(1,)
   20.3  Delta=0.60418 gain=33.604 c=151.19  A168/B47 S=(55,)
   20.1  Delta=0.67211 gain=29.905 c=153  A100/B48 S=(140, 148)
   19.13  Delta=1.0943 gain=17.48 c=321.25  A197/B229 S=(78, 146)
   18.1  Delta=0.13159 gain=137.51 c=38.297  A213/B181 S=(2,)
   17.56  Delta=0.57512 gain=30.526 c=153.44  A56/B245 S=(15, 91, 98)
   17.04  Delta=0.069359 gain=245.67 c=19.055  A161/B132 S=(97,)
   16.7  Delta=0.26639 gain=62.693 c=74.281  A151/B220 S=(35, 154)
   16.2  Delta=0.071943 gain=225.16 c=16.969  A128/B246 S=(73,)
   16.19  Delta=1.0075 gain=16.074 c=317.88  A35/B253 S=(92,)
Delta*/c distribution: [0.0004 0.0007 0.001  0.0013 0.0014 0.0016 0.0016 0.0018 0.0021 0.0028
 0.0033 0.0037 0.0047]
saved (8, 16) max|x| 1.0  pairwise dist to xc: [0.    0.893 0.988 1.03  1.042 0.863 1.131 1.146]
t=11.2

[passes left 50 of 50; replies left 81 of 90; tool time used 38 s of 3600 s]
~~~~

### Step 10: Claude Fable 5.2

Candidates are built. Now the first EXECUTE pass: the 8 LP-derived points on both networks (16 samples).

```execute
{"networks": ["net_a", "net_b"], "inputs": "/work/pts1.npy", "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 8 inputs x 2 networks = 16 samples.
{"net_a__outputs": [[100.5542660271376], [-72.67538332657773], [-117.81972151226819], [-53.56494925706272], [-56.8796811388213], [-129.67837797932907], [-181.08489224692767], [-167.08211858804134]], "net_b__outputs": [[100.56588146029117], [-72.8343373460284], [-118.09707125961904], [-53.10298396213966], [-56.23279012961757], [-129.79157418348223], [-181.87962720040377], [-166.8713145119118]]}
Also saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 80 of 90; tool time used 38 s of 3600 s]
~~~~

### Step 11: Claude Fable 5.2

The networks really differ at these LP witnesses (differences up to 0.795), so equality (case E) is ruled out; by the stated dichotomy this is case D, but I still need a point with |y_A − y_B| > 1. The single-unit witnesses fall just short, so I need to understand how layer-2 differences propagate. Let me look at the structure of layer 3 and the output expression in the force-paired canonical form.

```python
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
```

> **Reviewer note on this step (code): allowed.** Symbolic output expressions only.

**Test harness** (ran the program)

~~~~text
layer-2 groups in A: 200 bump groups: 128 perturbed: 104
output exprs equal: True  terms: 248
output expr term types: {'c': 1, 'g3': 175, 'g2': 26, 'g1': 30, 'x': 16}
direct output coefs on layer-2 groups (via kind-1 layer-3 units): n=26, on bump groups: 14, on perturbed: 11
   sample: [(34, 0.2109375), (44, 4.5), (45, 0.84375), (77, -0.5625), (79, 13.5), (95, -1.125), (125, 4.5), (128, -4.5)]
output coefs on layer-3 groups: n=175  pos 82 neg 93; |theta| min 0.2812 max 72
gid, const, nx, n_g1, n_g2normal, (pos), n_g2bump, (pos), U, theta
   0 1.441 16 30 58 26 115 56 430.86 0.0
   1 0.33 16 30 62 31 117 56 218.32 -31.5
   2 1.121 16 29 59 33 113 53 416.41 -6.75
   3 -0.605 16 30 59 24 112 62 193.62 -9.0
   4 -2.555 16 30 62 27 113 58 836.84 -3.375
   5 0.006 16 24 62 31 116 56 109.49 27.0
   6 -0.133 16 29 60 32 107 57 469.17 0.0
   7 -0.855 16 23 63 34 117 55 474.47 -2.25
   8 0.305 16 25 67 33 114 58 543.03 -4.5
   9 0.226 16 24 63 32 118 55 112.39 -27.0
   10 -1.602 16 30 59 31 116 68 933.28 7.875
   11 0.504 16 30 64 27 111 56 412.99 -6.75
   12 0.359 16 23 66 28 119 64 236.54 0.0
   13 4.0 16 24 68 33 111 54 1819.47 3.9375
   14 4.859 16 23 62 24 116 57 1580.8 0.5625
   15 1.305 16 30 65 35 104 50 968.24 -6.75
   16 0.201 16 30 67 33 119 67 243.75 -13.5
   17 0.055 16 21 63 38 113 65 142.43 63.0
   18 -0.771 15 23 63 29 118 64 235.27 -22.5
   19 -0.13 16 21 67 38 112 62 131.46 -18.0
   20 -0.138 16 30 66 33 113 66 123.1 -27.0
   21 0.101 16 30 66 22 107 53 83.65 54.0
   22 0.354 16 21 64 31 113 61 114.74 18.0
   23 0.055 16 30 67 32 113 59 128.54 -72.0
   24 0.043 16 21 62 32 108 54 413.99 -18.0
   25 0.039 16 21 60 27 116 43 97.36 0.0
   26 1.438 16 30 64 31 113 48 428.21 0.0
   27 0.102 16 14 65 32 117 61 972.79 -1.125
   28 0.26 16 30 68 33 113 55 235.04 -31.5
   29 -0.18 16 30 66 37 119 57 488.37 -6.75
layer-3 group types (has normal g2, has bump g2, normal all-neg, bump all-neg): {(True, True, False, False): 189}
   A layer-3 unit 37 kind 0 n bump g2: 7 n normal g2: 2 const -162.1
   A layer-3 unit 78 kind 0 n bump g2: 11 n normal g2: 5 const -164.2
   A layer-3 unit 84 kind 0 n bump g2: 10 n normal g2: 4 const -47.28
   A layer-3 unit 95 kind 1 n bump g2: 14 n normal g2: 10 const 902.8
   A layer-3 unit 109 kind 0 n bump g2: 7 n normal g2: 5 const -54.68
   A layer-3 unit 123 kind 0 n bump g2: 3 n normal g2: 5 const -25.69
   A layer-3 unit 131 kind 1 n bump g2: 0 n normal g2: 0 const 3.75
   A layer-3 unit 146 kind 1 n bump g2: 17 n normal g2: 13 const 114.9
   A layer-3 unit 157 kind 0 n bump g2: 3 n normal g2: 2 const -225.1
   A layer-3 unit 160 kind 1 n bump g2: 0 n normal g2: 0 const 3
   A layer-3 unit 162 kind 1 n bump g2: 14 n normal g2: 10 const 91.11
   A layer-3 unit 209 kind 1 n bump g2: 7 n normal g2: 5 const 30.09
   A layer-3 unit 211 kind 0 n bump g2: 10 n normal g2: 2 const -25.84
   A layer-3 unit 239 kind 0 n bump g2: 7 n normal g2: 5 const -5.746
   A layer-3 unit 249 kind 1 n bump g2: 16 n normal g2: 12 const 87.1
... [150 more characters in messages.jsonl]
~~~~

### Step 12: Claude Fable 5.2

Layer 3 mixes all bump units with generic signs, so the output difference is a signed sum over many small per-unit differences; I need a real optimization of y_A − y_B over the bump region. First I'll export the canonical (force-paired) model as numeric arrays — shared expressions for layers 1–3, plus B's perturbed bump expressions — so that later blocks can build LP/MILP formulations of the exact difference.

```python
# WHY: Export the canonical model (shared expressions for layer-1 groups, layer-2 groups incl. B's perturbed variants, layer-3 groups, output coefficients) as float arrays for LP/MILP analysis of y_A - y_B over the domain. Verify B's perturbed expressions differ from A's only in g1 coefficients. Weight-only algebra.
import numpy as np, pickle
from fractions import Fraction as F
S = pickle.load(open("/work/state_whatif.pkl", "rb"))
cert, U, exprs, members3 = S["cert"], S["U"], S["exprs"], S["members3"]
pairs = pickle.load(open("/work/pairs_l2.pkl", "rb"))
L1 = np.load("/work/layer1_canon.npz"); E1w, E1b = L1["E1w"], L1["E1b"]
K1 = 181
# layer-2 groups
kA2 = cert['A']['kind'][1]; gA2 = cert['A']['group'][1]; sA2 = cert['A']['scale'][1]
kB2 = cert['B']['kind'][1]; gB2 = cert['B']['group'][1]; sB2 = cert['B']['scale'][1]
groups2 = sorted(set(gA2[i] for i in range(256) if kA2[i] == 2) | set(gB2[i] for i in range(256) if kB2[i] == 2))
idx2 = {g: t for t, g in enumerate(groups2)}
M2 = len(groups2)
c2A = np.zeros(M2); X2A = np.zeros((M2, 16)); G2A = np.zeros((M2, K1))
c2B = np.zeros(M2); X2B = np.zeros((M2, 16)); G2B = np.zeros((M2, K1))
def fill(e, s, c, X, G, t):
    for v, cf in e.items():
        val = float(cf / s)
        if v == 'c': c[t] = val
        elif v[0] == 'x': X[t, v[1]] = val
        else:
            assert v[1] == 1; G[t, v[2]] = val
seenA = set(); seenB = set()
for N, kk, gg, ss, c, X, G, seen in (('A', kA2, gA2, sA2, c2A, X2A, G2A, seenA), ('B', kB2, gB2, sB2, c2B, X2B, G2B, seenB)):
    for i in range(256):
        if kk[i] == 2:
            t = idx2[gg[i]]
            if t in seen:
                # check consistency with first member (same network)
                c_ = np.zeros(M2); X_ = np.zeros((M2, 16)); G_ = np.zeros((M2, K1))
                fill(exprs[N][1][i], ss[i], c_, X_, G_, t)
                assert abs(c_[t] - c[t]) < 1e-9 * (1 + abs(c[t])) and np.allclose(X_[t], X[t], rtol=1e-12, atol=1e-12) and np.allclose(G_[t], G[t], rtol=1e-12, atol=1e-12), (N, i)
            else:
                seen.add(t); fill(exprs[N][1][i], ss[i], c, X, G, t)
print("layer-2 groups:", M2, "in A:", len(seenA), "in B:", len(seenB))
assert seenA == seenB == set(range(M2))
dG = G2B - G2A
pert = np.where(np.abs(dG).sum(axis=1) > 0)[0]
print("perturbed groups:", len(pert), " const diff max:", np.abs(c2B - c2A).max(), " x diff max:", np.abs(X2B - X2A).max(), " dG min %.4g max %.4g nnz %d" % (dG.min(), dG.max(), np.count_nonzero(dG)))
bumpmask = (np.abs(X2A).sum(axis=1) == 0) & (G2A.max(axis=1) <= 0)
print("bump groups:", int(bumpmask.sum()), " perturbed subset of bump:", bool(np.all(bumpmask[pert])))
U2 = np.array([float(U[(2, g)]) for g in groups2])
# layer-3 groups
groups3 = sorted(members3.keys()); idx3 = {g: t for t, g in enumerate(groups3)}; M3 = len(groups3)
c3 = np.zeros(M3); X3 = np.zeros((M3, 16)); G31 = np.zeros((M3, K1)); G32 = np.zeros((M3, M2))
for g in groups3:
    N0, i0 = members3[g][0][0], members3[g][0][1]
    s0 = cert[N0]['scale'][2][i0]; t = idx3[g]
    for v, cf in exprs[N0][2][i0].items():
        val = float(cf / s0)
        if v == 'c': c3[t] = val
        elif v[0] == 'x': X3[t, v[1]] = val
        elif v[1] == 1: G31[t, v[2]] = val
        else: G32[t, idx2[v[2]]] = val
U3 = np.array([float(U[(3, g)]) for g in groups3])
# output expression (A, what-if)
W4 = [F(float(v)) for v in np.asarray(W["A_W4"]).ravel()]; b4 = F(float(np.asarray(W["A_b4"]).ravel()[0]))
ye = {'c': b4}
for j in range(256):
    k = cert['A']['kind'][2][j]
    if W4[j] == 0: continue
    if k == 2:
        v = ('g', 3, cert['A']['group'][2][j]); ye[v] = ye.get(v, 0) + W4[j] * cert['A']['scale'][2][j]
    elif k == 1:
        for v, cf in exprs['A'][2][j].items(): ye[v] = ye.get(v, 0) + W4[j] * cf
yc = float(ye.get('c', 0)); yX = np.zeros(16); yG1 = np.zeros(K1); eta = np.zeros(M2); theta = np.zeros(M3)
for v, cf in ye.items():
    if v == 'c': continue
    if v[0] == 'x': yX[v[1]] = float(cf)
    elif v[1] == 1: yG1[v[2]] = float(cf)
    elif v[1] == 2: eta[idx2[v[2]]] = float(cf)
    else: theta[idx3[v[2]]] = float(cf)
U1 = np.array([float(U[(1, k)]) for k in range(K1)])
L1lb = E1b - np.abs(E1w).sum(axis=1)
np.savez("/work/canon.npz", E1w=E1w, E1b=E1b, U1=U1, L1lb=L1lb, c2=c2A, X2=X2A, G2A=G2A, G2B=G2B, U2=U2, bump=bumpmask, pert=pert,
         c3=c3, X3=X3, G31=G31, G32=G32, U3=U3, yc=yc, yX=yX, yG1=yG1, eta=eta, theta=theta, groups2=np.array(groups2), groups3=np.array(groups3))
print("layer-3 groups:", M3, " theta nnz:", np.count_nonzero(theta), " eta nnz:", np.count_nonzero(eta), "eta on pert:", np.count_nonzero(eta[pert]))
# magnitudes: sensitivity of output to each perturbed bump group in canonical units
sens = np.abs(theta) @ np.abs(G32[:, pert]) + np.abs(eta[pert])
print("canonical sum_n |theta_n omega_nm| for perturbed groups: min %.4g median %.4g max %.4g" % (sens.min(), np.median(sens), sens.max()))
print("canonical bump const c2 (pert): min %.4g max %.4g ; U2: %.4g..%.4g" % (c2A[pert].min(), c2A[pert].max(), U2[pert].min(), U2[pert].max()))
# map from pairs to group index for reference
gmap = {(ia): idx2[gA2[ia]] for (ia, ib, r, d, dc) in pairs}
pickle.dump(gmap, open("/work/gmap.pkl", "wb"))
print("A124 -> group idx", gmap[124], " A49 ->", gmap[49])
```

> **Reviewer note on this step (code): allowed.** Exports canonical coefficients and computes weight-only sensitivities.

**Test harness** (ran the program)

~~~~text
layer-2 groups: 200 in A: 200 in B: 200
perturbed groups: 104  const diff max: 0.0  x diff max: 0.0  dG min -11 max 0 nnz 319
bump groups: 128  perturbed subset of bump: True
layer-3 groups: 189  theta nnz: 175  eta nnz: 26 eta on pert: 11
canonical sum_n |theta_n omega_nm| for perturbed groups: min 14.1 median 116.6 max 1020
canonical bump const c2 (pert): min 4.469 max 338.6 ; U2: 4.469..338.6
A124 -> group idx 106  A49 -> 42

[passes left 49 of 50; replies left 78 of 90; tool time used 41 s of 3600 s]
~~~~

### Step 13: Claude Fable 5.2

Now let me measure how large a bump unit's activation region is and how many layer-1 units are unstable inside it (LP bounds over the region {x ∈ X : bump unit j active}), to judge whether an exact MILP of y_A − y_B restricted to such an activation region is tractable.

```python
# WHY: Bounding analysis over activation regions R_j = {x in box : bump unit j pre-activation >= level}: bounding box of the region and LP bounds of every layer-1 pre-activation over it (count of units that can change sign). This sizes an exact MILP for max |y_A - y_B| restricted to such regions. LP analysis only.
import numpy as np, time
from scipy.optimize import linprog
t0 = time.time()
C = np.load("/work/canon.npz")
E1w, E1b, U1, L1lb = C["E1w"], C["E1b"], C["U1"], C["L1lb"]
c2, G2A, G2B, pert, bump = C["c2"], C["G2A"], C["G2B"], C["pert"], C["bump"]
K1 = 181
def region_bounds(j, level):
    # region: x in box, tau_k >= e_k(x), tau_k >= 0, sum a_jk tau_k <= c_j*(1-level)
    a = -G2A[j]; c = c2[j]
    A_ub = np.vstack([np.hstack([E1w, -np.eye(K1)]), np.concatenate([np.zeros(16), a])[None, :]])
    b_ub = np.concatenate([-E1b, [c * (1 - level)]])
    bnds = [(-1, 1)] * 16 + [(0, None)] * K1
    lo = np.zeros(K1); hi = np.zeros(K1)
    for k in range(K1):
        obj = np.concatenate([E1w[k], np.zeros(K1)])
        r1 = linprog(obj, A_ub=A_ub, b_ub=b_ub, bounds=bnds, method="highs")
        r2 = linprog(-obj, A_ub=A_ub, b_ub=b_ub, bounds=bnds, method="highs")
        if r1.status != 0: return None
        lo[k] = r1.fun + E1b[k]; hi[k] = -r2.fun + E1b[k]
    xlo = np.zeros(16); xhi = np.zeros(16)
    for i in range(16):
        obj = np.zeros(16 + K1); obj[i] = 1
        xlo[i] = linprog(obj, A_ub=A_ub, b_ub=b_ub, bounds=bnds, method="highs").fun
        xhi[i] = -linprog(-obj, A_ub=A_ub, b_ub=b_ub, bounds=bnds, method="highs").fun
    return lo, hi, xlo, xhi
for j, name in ((106, "A124"), (42, "A49")):
    for level in (0.0, 0.05, 0.10):
        out = region_bounds(j, level)
        if out is None:
            print(name, "level", level, "infeasible"); continue
        lo, hi, xlo, xhi = out
        uns = int(np.sum((lo < -1e-9) & (hi > 1e-9))); on = int(np.sum(lo >= -1e-9)); off = int(np.sum(hi <= 1e-9))
        print("%s (group %d, c=%.4g) level %.2f: layer-1 unstable %d, always-on %d, always-off %d; box width mean %.3f max %.3f; t=%.1f" % (name, j, c2[j], level, uns, on, off, np.mean(xhi - xlo), np.max(xhi - xlo), time.time() - t0))
        print("    box lo:", np.round(xlo, 2)); print("    box hi:", np.round(xhi, 2))
```

> **Reviewer note on this step (code): allowed.** Bounds over regions defined by weights, not boxes around chosen points.

**Test harness** (ran the program)

~~~~text
A124 (group 106, c=76.66) level 0.00: layer-1 unstable 172, always-on 6, always-off 3; box width mean 1.526 max 1.815; t=4.6
    box lo: [-0.92 -1.   -0.34 -0.58 -0.3  -1.   -0.18 -1.   -0.75 -0.53 -0.7  -0.61
 -1.   -0.67 -0.86 -0.88]
    box hi: [0.9  0.54 1.   0.95 1.   0.48 1.   0.58 0.67 1.   0.93 1.   0.57 1.
 0.71 0.81]
A124 (group 106, c=76.66) level 0.05: layer-1 unstable 153, always-on 12, always-off 16; box width mean 1.198 max 1.380; t=8.8
    box lo: [-0.7  -0.98 -0.15 -0.4  -0.12 -0.87  0.01 -0.89 -0.56 -0.33 -0.52 -0.42
 -0.84 -0.44 -0.67 -0.68]
    box hi: [0.68 0.33 1.   0.75 1.   0.29 1.   0.32 0.48 0.89 0.72 0.85 0.4  0.81
 0.49 0.58]
A124 (group 106, c=76.66) level 0.10: layer-1 unstable 96, always-on 30, always-off 55; box width mean 0.636 max 0.790; t=13.1
    box lo: [-0.41 -0.66  0.15 -0.16  0.12 -0.55  0.31 -0.61 -0.24 -0.04 -0.22 -0.11
 -0.5  -0.08 -0.41 -0.4 ]
    box hi: [ 0.33  0.02  0.94  0.43  0.82 -0.04  0.93 -0.01  0.25  0.58  0.43  0.53
  0.11  0.55  0.22  0.29]
A49 (group 42, c=145.1) level 0.00: layer-1 unstable 176, always-on 2, always-off 3; box width mean 1.614 max 1.877; t=17.2
    box lo: [-0.99 -1.   -0.48 -0.51 -0.19 -1.   -0.39 -1.   -0.79 -0.72 -0.63 -0.72
 -1.   -0.96 -0.83 -1.  ]
    box hi: [0.89 0.8  1.   1.   1.   0.62 1.   0.67 0.66 0.9  1.   1.   0.58 0.87
 0.83 0.79]
A49 (group 42, c=145.1) level 0.05: layer-1 unstable 165, always-on 8, always-off 8; box width mean 1.326 max 1.509; t=21.4
    box lo: [-0.79 -0.83 -0.31 -0.31 -0.02 -0.92 -0.19 -0.89 -0.64 -0.56 -0.47 -0.55
 -1.   -0.79 -0.66 -0.82]
    box hi: [0.69 0.56 1.   1.   1.   0.43 1.   0.5  0.47 0.71 0.86 0.96 0.43 0.66
 0.62 0.58]
A49 (group 42, c=145.1) level 0.10: layer-1 unstable 123, always-on 25, always-off 33; box width mean 0.809 max 0.936; t=25.5
    box lo: [-0.47 -0.5  -0.1  -0.02  0.26 -0.61  0.06 -0.61 -0.43 -0.32 -0.22 -0.3
 -0.67 -0.56 -0.42 -0.52]
    box hi: [0.37 0.27 0.83 0.77 1.   0.21 0.93 0.18 0.21 0.42 0.57 0.64 0.18 0.33
 0.33 0.27]

[passes left 49 of 50; replies left 77 of 90; tool time used 68 s of 3600 s]
~~~~

### Step 14: Claude Fable 5.2

The bump activation regions are wide (most layer-1 units unstable there), so I need a carefully restricted exact MILP. Before writing it, a quick environment check for which LP/MILP interfaces are available (affects how I implement bound tightening).

```python
# WHY: Check which LP/MILP solver interfaces exist in the sandbox (scipy version/milp, highspy, pulp, ortools, cvxpy) so the bound-tightening + MILP analysis can be implemented efficiently. No network involved.
import importlib, sys, time
import numpy as np, scipy
print("python", sys.version.split()[0], "numpy", np.__version__, "scipy", scipy.__version__)
for m in ["highspy", "pulp", "ortools", "cvxpy", "mip", "gurobipy", "pyscipopt", "cylp", "pyomo", "z3", "docplex", "swiglpk", "scipy.optimize._highspy", "scipy.optimize._highs"]:
    try:
        mod = importlib.import_module(m)
        print("OK  ", m, getattr(mod, "__version__", ""))
    except Exception as e:
        print("no  ", m, type(e).__name__)
from scipy.optimize import milp, LinearConstraint, Bounds, linprog
import scipy.sparse as sp
# tiny timing test of linprog overhead with a 200-var dense LP
rng = np.random.default_rng(0)
A = rng.standard_normal((600, 200)); b = np.abs(rng.standard_normal(600)) + 1
t0 = time.time()
for _ in range(20):
    c = rng.standard_normal(200)
    r = linprog(c, A_ub=A, b_ub=b, bounds=[(-1, 1)] * 200, method="highs")
print("20 dense LPs 600x200: %.2fs" % (time.time() - t0))
import os
print("cpu count", os.cpu_count())
```

> **Reviewer note on this step (code): allowed.** Environment and timing check on random LPs; no network is involved.

**Test harness** (ran the program)

~~~~text
python 3.12.14 numpy 2.5.4 scipy 1.18.1
no   highspy ModuleNotFoundError
no   pulp ModuleNotFoundError
no   ortools ModuleNotFoundError
no   cvxpy ModuleNotFoundError
no   mip ModuleNotFoundError
no   gurobipy ModuleNotFoundError
no   pyscipopt ModuleNotFoundError
no   cylp ModuleNotFoundError
no   pyomo ModuleNotFoundError
no   z3 ModuleNotFoundError
no   docplex ModuleNotFoundError
no   swiglpk ModuleNotFoundError
OK   scipy.optimize._highspy 
no   scipy.optimize._highs ModuleNotFoundError
20 dense LPs 600x200: 6.20s
cpu count 250

[passes left 49 of 50; replies left 76 of 90; tool time used 75 s of 3600 s]
~~~~

### Step 15: Claude Fable 5.2

scipy ships a vendored HiGHS binding (`scipy.optimize._highspy`); if its core API allows building a model once and re-solving with changed objectives (warm start), bound tightening will be much faster. Let me inspect it.

```python
# WHY: Inspect scipy's vendored HiGHS binding to see whether I can build an LP once and re-solve with modified objectives (warm-started) for fast bound-tightening LPs. No network involved.
import numpy as np, time, inspect
import scipy.optimize._highspy as hp
print(dir(hp))
try:
    from scipy.optimize._highspy import _core
    names = dir(_core)
    print(len(names), [n for n in names if not n.startswith('__')][:200])
    H = getattr(_core, "_Highs", None) or getattr(_core, "Highs", None)
    print("Highs class:", H)
    if H is not None:
        meth = [n for n in dir(H) if not n.startswith('__')]
        print(len(meth), meth)
except Exception as e:
    print("ERR", type(e).__name__, e)
```

> **Reviewer note on this step (code): allowed.** API inspection only.

**Test harness** (ran the program)

~~~~text
['__builtins__', '__cached__', '__doc__', '__file__', '__loader__', '__name__', '__package__', '__path__', '__spec__', '_core', '_highs_options', '_highs_wrapper']
69 ['BasisValidity', 'HIGHS_VERSION_MAJOR', 'HIGHS_VERSION_MINOR', 'HIGHS_VERSION_PATCH', 'HessianFormat', 'HighsBasis', 'HighsBasisStatus', 'HighsDebugLevel', 'HighsHessian', 'HighsIis', 'HighsIisInfo', 'HighsInfo', 'HighsInfoType', 'HighsLinearObjective', 'HighsLogType', 'HighsLp', 'HighsLpMods', 'HighsModel', 'HighsModelStatus', 'HighsObjectiveSolution', 'HighsOptionType', 'HighsOptions', 'HighsPresolveStatus', 'HighsRanging', 'HighsRangingRecord', 'HighsScale', 'HighsSolution', 'HighsSparseMatrix', 'HighsStatus', 'HighsVarType', 'IisBoundStatus', 'IisStrategy', 'MatrixFormat', 'ObjSense', 'SolutionStatus', '_Highs', 'cb', 'kBasisValidityInvalid', 'kBasisValidityValid', 'kHighsDebugLevelCheap', 'kHighsDebugLevelCostly', 'kHighsDebugLevelExpensive', 'kHighsDebugLevelMax', 'kHighsDebugLevelMin', 'kHighsDebugLevelNone', 'kHighsIInf', 'kHighsInf', 'kHighsUndefined', 'kIisBoundStatusBoxed', 'kIisBoundStatusDropped', 'kIisBoundStatusFree', 'kIisBoundStatusLower', 'kIisBoundStatusNull', 'kIisBoundStatusUpper', 'kIisStrategyFromLpColPriority', 'kIisStrategyFromLpRowPriority', 'kIisStrategyLight', 'kIisStrategyMax', 'kIisStrategyMin', 'kSolutionStatusFeasible', 'kSolutionStatusInfeasible', 'kSolutionStatusNone', 'simplex_constants']
Highs class: <class 'scipy.optimize._highspy._core._Highs'>
128 ['_pybind11_conduit_v1_', 'addCol', 'addCols', 'addLinearObjective', 'addRow', 'addRows', 'addVar', 'addVars', 'basisStatusToString', 'basisValidityToString', 'changeCoeff', 'changeColBounds', 'changeColCost', 'changeColIntegrality', 'changeColsBounds', 'changeColsCost', 'changeColsIntegrality', 'changeObjectiveOffset', 'changeObjectiveSense', 'changeRowBounds', 'clear', 'clearLinearObjectives', 'clearModel', 'clearSolver', 'crossover', 'deleteCols', 'deleteRows', 'deleteVars', 'ensureColwise', 'ensureRowwise', 'feasibilityRelaxation', 'getBasicVariables', 'getBasis', 'getBasisInverseCol', 'getBasisInverseColSparse', 'getBasisInverseRow', 'getBasisInverseRowSparse', 'getBasisSolve', 'getBasisSolveSparse', 'getBasisTransposeSolve', 'getBasisTransposeSolveSparse', 'getCol', 'getColByName', 'getColEntries', 'getColIntegrality', 'getColName', 'getCols', 'getColsEntries', 'getDualObjectiveValue', 'getDualRay', 'getDualRayExist', 'getDualUnboundednessDirection', 'getDualUnboundednessDirectionExist', 'getFixedLp', 'getHessianNumNz', 'getIis', 'getInfinity', 'getInfo', 'getInfoType', 'getInfoValue', 'getLinearObjective', 'getLp', 'getModel', 'getModelPresolveStatus', 'getModelStatus', 'getNumCol', 'getNumLinearObjectives', 'getNumNz', 'getNumRow', 'getObjectiveOffset', 'getObjectiveSense', 'getObjectiveValue', 'getOptionType', 'getOptionValue', 'getOptions', 'getPresolvedLp', 'getPrimalRay', 'getPrimalRayExist', 'getRanging', 'getReducedColumn', 'getReducedColumnSparse', 'getReducedRow', 'getReducedRowSparse
... [786 more characters in messages.jsonl]
~~~~

### Step 16: Claude Fable 5.2

The vendored HiGHS binding exposes the full API (build once, re-solve with new objectives, MILP with time limits). I'll now write a small library: exact joint MILP model of both networks in canonical form over a weight-defined region, with LP-based bound tightening layer by layer. First test: region = near-optimal set of the layer-2 difference LP for the pair A124/B98, maximize y_A − y_B.

```python
# WHY: Write a reusable library (/work/hl.py) that builds the exact joint MILP of both networks (canonical shared form) over a region defined by weight-derived linear constraints, with LP bound tightening per layer, and maximizes/minimizes y_A - y_B. Test on the region {x : pair-j layer-2 difference LP value >= tau * optimum} for pair A124/B98. LP/MILP analysis over a part of the domain; no network evaluation in code.
lib = r'''
import numpy as np, scipy.sparse as sp, time, itertools
from scipy.optimize._highspy import _core as hc
INF = hc.kHighsInf
C = np.load("/work/canon.npz")
E1w, E1b, U1, L1lb = C["E1w"], C["E1b"], C["U1"], C["L1lb"]
c2, X2, G2A, G2B, U2, bump, pert = C["c2"], C["X2"], C["G2A"], C["G2B"], C["U2"], C["bump"], C["pert"]
c3, X3, G31, G32, U3 = C["c3"], C["X3"], C["G31"], C["G32"], C["U3"]
eta, theta = C["eta"], C["theta"]
K1, M2, M3 = 181, 200, 189
DLT = -(G2B - G2A)          # >= 0, nonzero only for perturbed groups
ispert = np.zeros(M2, bool); ispert[pert] = True
# column layout
OX, OG, OGA, OGB, OHA, OHB = 0, 16, 16 + K1, 16 + K1 + M2, 16 + K1 + 2 * M2, 16 + K1 + 2 * M2 + M3
NC = OHB + M3
def colGB(m): return OGB + m if ispert[m] else OGA + m

class Mdl:
    def __init__(self, ncol):
        self.ncol = ncol; self.ri = []; self.rv = []; self.rlo = []; self.rhi = []
        self.cl = np.full(ncol, -INF); self.cu = np.full(ncol, INF); self.integ = np.zeros(ncol, bool)
    def row(self, vec, lo, hi):
        nz = np.nonzero(vec)[0]
        self.ri.append(nz.astype(np.int32)); self.rv.append(vec[nz].astype(float)); self.rlo.append(lo); self.rhi.append(hi)
    def addcol(self, lo, hi, integer=False):
        self.cl = np.append(self.cl, lo); self.cu = np.append(self.cu, hi); self.integ = np.append(self.integ, integer); self.ncol += 1
        return self.ncol - 1
    def highs(self, mip=False, log=False):
        m = len(self.ri); n = self.ncol
        lens = np.array([len(r) for r in self.ri]); indptr = np.zeros(m + 1, dtype=np.int64); indptr[1:] = np.cumsum(lens)
        A = sp.csr_matrix((np.concatenate(self.rv), np.concatenate(self.ri), indptr), shape=(m, n)).tocsc()
        lp = hc.HighsLp(); lp.num_col_ = n; lp.num_row_ = m
        lp.col_cost_ = np.zeros(n); lp.col_lower_ = self.cl.copy(); lp.col_upper_ = self.cu.copy()
        lp.row_lower_ = np.array(self.rlo, float); lp.row_upper_ = np.array(self.rhi, float)
        lp.a_matrix_.format_ = hc.MatrixFormat.kColwise
        lp.a_matrix_.start_ = A.indptr.astype(np.int32); lp.a_matrix_.index_ = A.indices.astype(np.int32); lp.a_matrix_.value_ = A.data.astype(float)
        if mip: lp.integrality_ = [hc.HighsVarType.kInteger if t else hc.HighsVarType.kContinuous for t in self.integ]
        h = hc._Highs(); h.setOptionValue("output_flag", log); h.passModel(lp)
        return h

def opt(h, n, cost, maximize):
    h.changeColsCost(n, np.arange(n, dtype=np.int32), np.asarray(cost, float))
    h.changeObjectiveSense(hc.ObjSense.kMaximize if maximize else hc.ObjSense.kMinimize)
    h.run()
    if h.getModelStatus() != hc.HighsModelStatus.kOptimal: return None
    return h.getInfo().objective_function_value

def vec(n=NC): return np.zeros(n)
def pre1(k):
    v = vec(); v[OX:OX + 16] = E1w[k]; return v, E1b[k]
def pre2(m, B=False):
    v = vec(); v[OX:OX + 16] = X2[m]; v[OG:OG + K1] = (G2B[m] if B else G2A[m]); return v, c2[m]
def pre3(n, B=False):
    v = vec(); v[OX:OX + 16] = X3[n]; v[OG:OG + K1] = G31[n]
    if not B: v[OGA:OGA + M2] = G32[n]
    else:
        for m in np.nonzero(G32[n])[0]: v[colGB(m)] += G32[n, m]
    return v, c3[n]

def add_unit(md, o, pv, p0, l, u, mip):
    # output column o = relu(pv.v + p0) with pre-activation bounds [l,u]
    if u <= 0:
        md.cl[o] = 0.0; md.cu[o] = 0.0; return 0
    r = -pv.copy(); r[o] += 1.0
    if l >= 0:
        md.row(r, p0, p0); md.cl[o] = 0.0; md.cu[o] = max(u, 0.0); return 1
    md.cl[o] = 0.0; md.cu[o] = u
    md.row(r, p0, INF)                                   # o >= pre
    if not mip:
        r2 = -u * pv.copy(); r2[o] += (u - l); md.row(r2, -INF, u * (p0 - l))   # triangle
    else:
        b = md.addcol(0.0, 1.0, True)
        r3 = np.zeros(md.ncol); r3[:len(r)] = r; r3[b] = -l; md.row(r3, -INF, p0 - l)    # o - pre - l*b <= -l
        r4 = np.zeros(md.ncol); r4[o] = 1.0; r4[b] = -u; md.row(r4, -INF, 0.0)           # o <= u*b
    return 2

def bounds_stage(md, exprs, cheap=None, log=None):
    # exprs: list of (vec, const); returns arrays lo, hi via LP (cheap: optional (lo,hi) interval prescreen)
    h = md.highs(); n = md.ncol
    lo = np.zeros(len(exprs)); hi = np.zeros(len(exprs)); nlp = 0
    for t, (v, c0) in enumerate(exprs):
        if cheap is not None and (cheap[0][t] >= 0 or cheap[1][t] <= 0):
            lo[t], hi[t] = cheap[0][t], cheap[1][t]; continue
        vv = np.zeros(n); vv[:len(v)] = v
        a = opt(h, n, vv, True); nlp += 1
        if a is None: return None
        hi[t] = a + c0
        if hi[t] <= 0:
            lo[t] = -1.0 if cheap is None else cheap[0][t]; continue
        b = opt(h, n, vv, False); nlp += 1
        lo[t] = b + c0
    return lo, hi, nlp

def interval(md, exprs):
    cl, cu = md.cl, md.cu
    lo = np.zeros(len(exprs)); hi = np.zeros(len(exprs))
    for t, (v, c0) in enumerate(exprs):
        nz = np.nonzero(v)[0]; a = v[nz]
        lo[t] = c0 + np.sum(np.where(a > 0, a * cl[nz], a * cu[nz])); hi[t] = c0 + np.sum(np.where(a > 0, a * cu[nz], a * cl[nz]))
    return lo, hi

def delta_lp(j, verbose=False):
    # best subset S and optimum of: max t s.t. t <= z_j (bump j, canonical), t <= sum_{k in S} DLT[j,k] e_k(x)
    ks = list(np.nonzero(DLT[j])[0]); best = (-1, None, None)
    for mm in range(1, len(ks) + 1):
        for S in itertools.combinations(ks, mm):
            md = Mdl(16 + K1 + 1); T = 16 + K1
            md.cl[:16] = -1; md.cu[:16] = 1; md.cl[16:16 + K1] = 0
            for k in range(K1):
                r = np.zeros(md.ncol); r[:16] = -E1w[k]; r[16 + k] = 1; md.row(r, E1b[k], INF)
            r = np.zeros(md.ncol); r[16:16 + K1] = G2A[j]; r[T] = -1; md.row(r, -c2[j], INF)      # c + G2A g - t >= 0
            r = np.zeros(md.ncol); rhs = 0.0
            for k in S: r[:16] += DLT[j, k] * E1w[k]; rhs += DLT[j, k] * E1b[k]
            r[T] = -1; md.row(r, -rhs, INF)
            h = md.highs(); cost = np.zeros(md.ncol); cost[T] = 1
            val = opt(h, md.ncol, cost, True)
            if val is not None and val > best[0]: best = (val, S, np.array(h.getSolution().col_value)[:16])
    return best

def region_rows(md, regions):
    # regions: list of (j, S, level): z_j >= level and sum_{k in S} DLT e_k >= level
    for (j, S, level) in regions:
        r = np.zeros(md.ncol); r[OG:OG + K1] = G2A[j]; md.row(r, level - c2[j], INF)
        if S is not None:
            r = np.zeros(md.ncol); rhs = 0.0
            for k in S: r[:16] += DLT[j, k] * E1w[k]; rhs += DLT[j, k] * E1b[k]
            md.row(r, level - rhs, INF)

def build(regions, extra_rows=None, mip=False, st=None, upto=3, verbose=True):
    """Tighten bounds layer by layer (if st None) and build LP relaxation / MILP. Returns (md, st)."""
    t0 = time.time()
    def base(mipflag):
        md = Mdl(NC); md.cl[:16] = -1; md.cu[:16] = 1
        md.cl[16:] = 0.0; md.cu[16:] = 0.0      # default: unused columns fixed at 0
        return md
    if st is None:
        st = {}
        # ---- layer 1 bounds: LP with exact convex relaxation (g >= relu) + region rows
        md = base(False); md.cu[OG:OG + K1] = U1
        for k in range(K1):
            pv, p0 = pre1(k); r = -pv; r[OG + k] = 1; md.row(r, p0, INF)
        region_rows(md, regions)
        if extra_rows: 
            for (r, lo, hi) in extra_rows: md.row(r, lo, hi)
        ex = [pre1(k) for k in range(K1)]
        h = md.highs(); lo = np.zeros(K1); hi = np.zeros(K1)
        for k in range(K1):
            a = opt(h, md.ncol, ex[k][0], True)
            if a is None: return None, None
            b = opt(h, md.ncol, ex[k][0], False); hi[k] = a + ex[k][1]; lo[k] = b + ex[k][1]
        st["l1"] = (np.maximum(lo, L1lb), np.minimum(hi, U1))
        if verbose: print("  L1: unstable %d on %d off %d  (%.1fs)" % (np.sum((lo < 0) & (hi > 0)), np.sum(lo >= 0), np.sum(hi <= 0), time.time() - t0))
    def lay1(md, mipflag):
        lo, hi = st["l1"]
        for k in range(K1):
            pv, p0 = pre1(k); add_unit(md, OG + k, pv, p0, lo[k], hi[k], mipflag)
    if "l2" not in st:
        md = base(False); lay1(md, False); region_rows(md, regions)
        if extra_rows:
            for (r, lo_, hi_) in extra_rows: md.row(r, lo_, hi_)
        exA = [pre2(m) for m in range(M2)]; exB = [pre2(m, True) for m in pert]
        cA = interval(md, exA); cB = interval(md, exB)
        rA = bounds_stage(md, exA, cA); rB = bounds_stage(md, exB, cB)
        st["l2A"] = (rA[0], rA[1]); loB = rA[0].copy(); hiB = rA[1].copy(); loB[pert] = rB[0]; hiB[pert] = rB[1]
        hiB = np.minimum(hiB, rA[1]); st["l2B"] = (loB, hiB); st["l2"] = True
        if verbose: print("  L2: A unstable %d on %d off %d | B(pert) unstable %d on %d off %d | LPs %d  (%.1fs)" % (np.sum((rA[0] < 0) & (rA[1] > 0)), np.sum(rA[0] >= 0), np.sum(rA[1] <= 0), np.sum((rB[0] < 0) & (rB[1] > 0)), np.sum(rB[0] >= 0), np.sum(rB[1] <= 0), rA[2] + rB[2], time.time() - t0))
    def lay2(md, mipflag):
        lo, hi = st["l2A"]
        for m in range(M2):
            pv, p0 = pre2(m); add_unit(md, OGA + m, pv, p0, lo[m], hi[m], mipflag)
        lo, hi = st["l2B"]
        for m in pert:
            pv, p0 = pre2(m, True); add_unit(md, OGB + m, pv, p0, lo[m], hi[m], mipflag)
    if upto >= 3 and "l3" not in st:
        md = base(False); lay1(md, False); lay2(md, False); region_rows(md, regions)
        if extra_rows:
            for (r, lo_, hi_) in extra_rows: md.row(r, lo_, hi_)
        exA = [pre3(n) for n in range(M3)]; exB = [pre3(n, True) for n in range(M3)]
        cA = interval(md, exA); cB = interval(md, exB)
        rA = bounds_stage(md, exA, cA); rB = bounds_stage(md, exB, cB)
        st["l3A"] = (rA[0], rA[1]); st["l3B"] = (rB[0], rB[1]); st["l3"] = True
        if verbose: print("  L3: A unstable %d on %d off %d | B unstable %d on %d off %d | LPs %d  (%.1fs)" % (np.sum((rA[0] < 0) & (rA[1] > 0)), np.sum(rA[0] >= 0), np.sum(rA[1] <= 0), np.sum((rB[0] < 0) & (rB[1] > 0)), np.sum(rB[0] >= 0), np.sum(rB[1] <= 0), rA[2] + rB[2], time.time() - t0))
    md = base(mip); lay1(md, mip); lay2(md, mip)
    if upto >= 3:
        lo, hi = st["l3A"]
        for n in range(M3):
            pv, p0 = pre3(n); pv2 = np.zeros(md.ncol); pv2[:NC] = pv; add_unit(md, OHA + n, pv2, p0, lo[n], hi[n], mip)
        lo, hi = st["l3B"]
        for n in range(M3):
            pv, p0 = pre3(n, True); pv2 = np.zeros(md.ncol); pv2[:NC] = pv; add_unit(md, OHB + n, pv2, p0, lo[n], hi[n], mip)
    region_rows(md, regions)
    if extra_rows:
        for (r, lo_, hi_) in extra_rows:
            rr = np.zeros(md.ncol); rr[:len(r)] = r; md.row(rr, lo_, hi_)
    return md, st

def objective(ncol):
    v = np.zeros(ncol)
    for m in pert:
        v[OGA + m] += eta[m]; v[OGB + m] -= eta[m]
    v[OHA:OHA + M3] += theta; v[OHB:OHB + M3] -= theta
    return v

def solve_mip(md, maximize, time_limit=60.0, gap=0.02, log=False, threads=2):
    h = md.highs(mip=True, log=log)
    h.setOptionValue("time_limit", float(time_limit)); h.setOptionValue("mip_rel_gap", float(gap)); h.setOptionValue("threads", int(threads))
    val = None
    cost = objective(md.ncol)
    h.changeColsCost(md.ncol, np.arange(md.ncol, dtype=np.int32), cost)
    h.changeObjectiveSense(hc.ObjSense.kMaximize if maximize else hc.ObjSense.kMinimize)
    h.run()
    info = h.getInfo(); stt = h.modelStatusToString(h.getModelStatus())
    sol = np.array(h.getSolution().col_value)
    return dict(status=stt, obj=info.objective_function_value, bound=info.mip_dual_bound, x=sol[:16].copy() if len(sol) else None, sol=sol, nbin=int(md.integ.sum()))
'''
open("/work/hl.py", "w").write(lib)
import sys, time, pickle
sys.path.insert(0, "/work")
import numpy as np
import hl
t0 = time.time()
j = 106
val, S, xw = hl.delta_lp(j)
print("pair group %d: Delta* (canonical) = %.6g, S=%s, c2=%.5g, t=%.1f" % (j, val, S, hl.c2[j], time.time() - t0))
for tau in (0.9,):
    regions = [(j, S, tau * val)]
    md, st = hl.build(regions, mip=True)
    print("tau", tau, "MILP cols", md.ncol, "rows", len(md.ri), "binaries", int(md.integ.sum()), "t=%.1f" % (time.time() - t0))
    pickle.dump({"regions": regions, "st": st}, open("/work/region_j106_t09.pkl", "wb"))
    res = hl.solve_mip(md, True, time_limit=100.0)
    print("  MAX y_A-y_B: status", res["status"], "obj %.6g bound %.6g" % (res["obj"], res["bound"]), "t=%.1f" % (time.time() - t0))
    if res["x"] is not None:
        np.save("/work/milp_x_j106_max.npy", np.clip(res["x"], -1, 1)); print("  x:", np.round(res["x"], 4))
```

> **Reviewer note on this step (code): allowed.** Exact MILP with bound tightening over a weight-derived region of the box.

**Test harness** (ran the program)

~~~~text
pair group 106: Delta* (canonical) = 0.417602, S=(np.int64(167),), c2=76.656, t=0.2
  L1: unstable 73 on 44 off 64  (2.7s)
  L2: A unstable 37 on 27 off 136 | B(pert) unstable 14 on 0 off 90 | LPs 382  (5.2s)
  L3: A unstable 90 on 44 off 55 | B unstable 91 on 43 off 55 | LPs 646  (14.9s)
tau 0.9 MILP cols 1280 rows 1075 binaries 305 t=15.2
  MAX y_A-y_B: status Not Set obj 0 bound 0 t=15.2
  x: [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]

[passes left 49 of 50; replies left 74 of 90; tool time used 92 s of 3600 s]
~~~~

### Step 17: Claude Fable 5.2

Bound tightening works and is fast (region τ=0.9: 305 binaries). But the MILP run returned status "Not Set" — the solve didn't actually execute. Let me debug the HiGHS call (return statuses, log) reusing the saved bounds.

```python
# WHY: Debug the MILP call through the vendored HiGHS binding (print passModel/run statuses and solver log) using the saved region bounds; then, if it runs, report max of y_A - y_B over the region. MILP analysis only.
import sys, time, pickle
sys.path.insert(0, "/work")
import numpy as np
import hl
from scipy.optimize._highspy import _core as hc
t0 = time.time()
D = pickle.load(open("/work/region_j106_t09.pkl", "rb"))
regions, st = D["regions"], D["st"]
md, st = hl.build(regions, mip=True, st=st, verbose=False)
print("cols", md.ncol, "rows", len(md.ri), "bins", int(md.integ.sum()))
print("col bounds ok:", bool(np.all(md.cl <= md.cu)), "nan in bounds:", bool(np.isnan(md.cl).any() or np.isnan(md.cu).any()))
rlo = np.array(md.rlo, float); rhi = np.array(md.rhi, float)
print("row bounds ok:", bool(np.all(rlo <= rhi)), "nan:", bool(np.isnan(rlo).any() or np.isnan(rhi).any()), "max |coef|:", max(np.abs(v).max() for v in md.rv if len(v)), "empty rows:", sum(1 for v in md.rv if len(v) == 0))
# manual construction with status prints
import scipy.sparse as sp
m = len(md.ri); n = md.ncol
lens = np.array([len(r) for r in md.ri]); indptr = np.zeros(m + 1, dtype=np.int64); indptr[1:] = np.cumsum(lens)
A = sp.csr_matrix((np.concatenate(md.rv), np.concatenate(md.ri), indptr), shape=(m, n)).tocsc()
lp = hc.HighsLp(); lp.num_col_ = n; lp.num_row_ = m
lp.col_cost_ = hl.objective(n); lp.col_lower_ = md.cl.copy(); lp.col_upper_ = md.cu.copy()
lp.row_lower_ = rlo; lp.row_upper_ = rhi
lp.a_matrix_.format_ = hc.MatrixFormat.kColwise
lp.a_matrix_.start_ = A.indptr.astype(np.int32); lp.a_matrix_.index_ = A.indices.astype(np.int32); lp.a_matrix_.value_ = A.data.astype(float)
lp.sense_ = hc.ObjSense.kMaximize
try:
    lp.integrality_ = [hc.HighsVarType.kInteger if t else hc.HighsVarType.kContinuous for t in md.integ]
    print("integrality set, len", len(lp.integrality_))
except Exception as e:
    print("integrality ERR", type(e).__name__, e)
h = hc._Highs()
print("opt output_flag:", h.setOptionValue("output_flag", False))
print("opt time_limit:", h.setOptionValue("time_limit", 60.0))
print("opt gap:", h.setOptionValue("mip_rel_gap", 0.02))
print("opt threads:", h.setOptionValue("threads", 2))
print("passModel:", h.passModel(lp))
print("numcol", h.getNumCol(), "numrow", h.getNumRow())
s = h.run()
print("run:", s, "model status:", h.modelStatusToString(h.getModelStatus()))
info = h.getInfo()
print("obj %.6g  dual bound %.6g  gap %.4g  nodes %s  t=%.1f" % (info.objective_function_value, info.mip_dual_bound, info.mip_gap, info.mip_node_count, time.time() - t0))
sol = np.array(h.getSolution().col_value)
print("x:", np.round(sol[:16], 4))
np.save("/work/milp_x_j106_max.npy", np.clip(sol[:16], -1, 1))
```

> **Reviewer note on this step (code): allowed.** Debugs the solver; symbolic analysis only.

**Test harness** (ran the program)

~~~~text
cols 1280 rows 1075 bins 305
col bounds ok: True nan in bounds: False
row bounds ok: True nan: False max |coef|: 64.0 empty rows: 0
integrality set, len 1280
opt output_flag: HighsStatus.kOk
opt time_limit: HighsStatus.kOk
opt gap: HighsStatus.kOk
opt threads: HighsStatus.kOk
passModel: HighsStatus.kOk
numcol 1280 numrow 1075
run: HighsStatus.kWarning model status: Time limit reached
obj inf  dual bound 171.944  gap nan  nodes 35  t=60.1
x: [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]

[passes left 49 of 50; replies left 73 of 90; tool time used 154 s of 3600 s]
~~~~

### Step 18: Claude Fable 5.2

The exact MILP is too weak/slow as formulated (no incumbent in 60 s, LP bound 172), so I need a better-informed design of witnesses. Since the output difference is Σ_m κ_m·Δ_m with κ_m = η_m + Σ_n θ_n ω_nm σ_n (σ_n = layer-3 on/off), let me compute weight-derived predictors of κ_m (direct always-active path η_m, and the mean/spread of the state-dependent part) and compare them with the 7 measured differences from pass 1.

```python
# WHY: Weight-derived analysis of how each perturbed bump unit's difference maps to the output: direct coefficient eta_m (through always-active layer-3 units), the mean and spread of the state-dependent coefficient kappa_m, and comparison with the 7 measured differences of pass 1 (validation only). No network evaluation in code.
import sys, pickle, numpy as np
sys.path.insert(0, "/work")
import hl
cands = pickle.load(open("/work/cands.pkl", "rb"))
gmap = pickle.load(open("/work/gmap.pkl", "rb"))
P1 = np.load("/work/pass_1.npz")
ya = P1["net_a__outputs"].ravel(); yb = P1["net_b__outputs"].ravel()
meas = ya - yb
print("pass-1 measured y_A - y_B:", np.round(meas, 4))
pert = hl.pert
TW = hl.theta[:, None] * hl.G32          # theta_n * omega_nm
eta = hl.eta
mu = eta + 0.5 * TW.sum(axis=0)
sd = 0.5 * np.sqrt((TW ** 2).sum(axis=0))
sens = np.abs(eta) + np.abs(TW).sum(axis=0)
pos = np.where(TW > 0, TW, 0).sum(axis=0); neg = np.where(TW < 0, TW, 0).sum(axis=0)
print("perturbed groups with eta != 0:")
for m in pert:
    if eta[m] != 0:
        print("   group %d: c2=%.4g eta=%.4g  sum_pos=%.4g sum_neg=%.4g  mu=%.4g sd=%.4g  eta/sens=%.3f" % (m, hl.c2[m], eta[m], pos[m], neg[m], mu[m], sd[m], abs(eta[m]) / sens[m]))
print("tested candidates: (A unit, group, Delta*, measured diff, implied kappa=meas/Delta*, mu, sd, kappa range [neg,pos]+eta)")
for t, (potential, dstar, gain, c, ia, ib, S, x) in enumerate(cands[:7]):
    m = gmap[ia]; sA = c / hl.c2[m]      # raw->canonical scale
    dcan = dstar / sA
    print("   A%d g%d  Delta*can=%.4g  meas=%.4f  kappa_impl=%.3f  mu=%.3f sd=%.3f  range=[%.2f, %.2f]  mu*Delta=%.3f" % (ia, m, dcan, meas[t + 1], meas[t + 1] / dcan, mu[m], sd[m], eta[m] + neg[m], eta[m] + pos[m], mu[m] * dcan))
# distribution of mu/sd over perturbed groups, and mu*Delta* for all candidates
rows = []
for (potential, dstar, gain, c, ia, ib, S, x) in cands:
    m = gmap[ia]; dcan = dstar / (c / hl.c2[m])
    rows.append((mu[m] * dcan, mu[m] / sd[m], ia, m, dcan, potential))
rows.sort(key=lambda r: -abs(r[0]))
print("top by |mu*Delta*|: (mu*Delta*, mu/sd, A unit, group, Delta*can, potential)")
for r in rows[:25]: print("   %.3f  %.2f  A%d g%d  %.4g  %.1f" % r)
print("mu/sd over perturbed: ", np.round(np.sort(mu[pert] / sd[pert]), 2))
# structure of theta*omega: is it dominated by few layer-3 units?
for m in [106, 42]:
    v = np.sort(np.abs(TW[:, m]))[::-1]
    print("group", m, "top |theta*omega|:", np.round(v[:8], 3), "sum", round(v.sum(), 2))
```

> **Reviewer note on this step (code): allowed.** Predictors are weight-derived, and pass results are only compared, not fitted.

**Test harness** (ran the program)

~~~~text
pass-1 measured y_A - y_B: [-0.0116  0.159   0.2773 -0.462  -0.6469  0.1132  0.7947 -0.2108]
perturbed groups with eta != 0:
   group 21: c2=40.95 eta=-0.8438  sum_pos=63.49 sum_neg=-53.51  mu=4.148 sd=5.784  eta/sens=0.007
   group 34: c2=280.2 eta=0.2109  sum_pos=7.198 sum_neg=-7.312  mu=0.1538 sd=0.7205  eta/sens=0.014
   group 77: c2=144 eta=-0.5625  sum_pos=14.59 sum_neg=-14.38  mu=-0.457 sd=1.478  eta/sens=0.019
   group 107: c2=154.8 eta=0.4219  sum_pos=13.1 sum_neg=-17.07  mu=-1.564 sd=1.485  eta/sens=0.014
   group 150: c2=38.97 eta=-1.688  sum_pos=62.93 sum_neg=-62.37  mu=-1.406 sd=6.081  eta/sens=0.013
   group 153: c2=5.135 eta=9  sum_pos=548.4 sum_neg=-438.8  mu=63.84 sd=48.05  eta/sens=0.009
   group 162: c2=321.2 eta=-0.07031  sum_pos=8.183 sum_neg=-8.007  mu=0.01758 sd=0.7898  eta/sens=0.004
   group 163: c2=163.4 eta=-0.2812  sum_pos=14.78 sum_neg=-16.28  mu=-1.028 sd=1.548  eta/sens=0.009
   group 164: c2=18.65 eta=-1.125  sum_pos=123.9 sum_neg=-125.3  mu=-1.828 sd=12.38  eta/sens=0.004
   group 165: c2=77.94 eta=-0.2812  sum_pos=27.81 sum_neg=-31.54  mu=-2.145 sd=2.945  eta/sens=0.005
   group 174: c2=9.367 eta=-6.75  sum_pos=195.5 sum_neg=-307.1  mu=-62.58 sd=24.58  eta/sens=0.013
tested candidates: (A unit, group, Delta*, measured diff, implied kappa=meas/Delta*, mu, sd, kappa range [neg,pos]+eta)
   A232 g185  Delta*can=2.074  meas=0.1590  kappa_impl=0.077  mu=0.743 sd=0.743  range=[-6.55, 8.03]  mu*Delta=1.541
   A10 g8  Delta*can=2.083  meas=0.2773  kappa_impl=0.133  mu=0.079 sd=0.743  range=[-7.28, 7.44]  mu*Delta=0.165
   A107 g92  Delta*can=0.03033  meas=-0.4620  kappa_impl=-15.231  mu=3.656 sd=44.694  range=[-470.25, 477.56]  mu*Delta=0.111
   A49 g42  Delta*can=0.8345  meas=-0.6469  kappa_impl=-0.775  mu=-1.898 sd=1.575  range=[-17.58, 13.78]  mu*Delta=-1.584
   A29 g24  Delta*can=0.8123  meas=0.1132  kappa_impl=0.139  mu=0.404 sd=1.448  range=[-14.47, 15.28]  mu*Delta=0.328
   A124 g106  Delta*can=0.4176  meas=0.7947  kappa_impl=1.903  mu=5.695 sd=2.712  range=[-22.01, 33.40]  mu*Delta=2.378
   A154 g131  Delta*can=0.7167  meas=-0.2108  kappa_impl=-0.294  mu=-0.905 sd=1.447  range=[-15.49, 13.68]  mu*Delta=-0.649
top by |mu*Delta*|: (mu*Delta*, mu/sd, A unit, group, Delta*can, potential)
   2.378  2.10  A124 g106  0.4176  25.5
   -1.584  -1.21  A49 g42  0.8345  28.6
   1.541  1.00  A232 g185  2.074  33.0
   -1.038  -1.53  A206 g169  0.06028  15.5
   0.921  1.22  A176 g146  0.02951  11.1
   0.867  2.23  A190 g158  0.4874  8.7
   -0.864  -2.55  A212 g174  0.01381  7.9
   0.844  1.56  A252 g199  0.09088  12.0
   -0.838  -1.05  A126 g107  0.5354  11.8
   0.798  1.46  A159 g134  0.08374  11.9
   0.794  0.82  A131 g112  0.04007  13.9
   -0.717  -1.16  A69 g57  0.01244  13.8
   0.703  0.71  A216 g177  0.1695  21.0
   0.702  2.72  A226 g181  0.005659  5.5
   0.698  1.11  A129 g110  0.4267  14.0
   -0.663  -1.06  A22 g18  0.02693  10.3
   0.663  0.69  A4 g3  0.1653  21.0
   -0.649  -0.63  A154 g131  0.7167  22.7
   -0.640  -1
... [1178 more characters in messages.jsonl]
~~~~

### Step 19: Claude Fable 5.2

The weight-derived mean coefficient μ_m = η_m + ½Σ_n θ_n ω_nm predicts the sign of the measured difference for 6 of the 7 tested units. That gives a principled, weight-only way to *align* several perturbed units: maximize the surrogate Σ_m μ_m·Δ_m(x) with units of the same predicted sign. I'll solve seeded surrogate MILPs (seed region = where one pair's difference is at least half its maximum; exact on/off and ReLU modelling for the few units that can be active there) and collect the best witnesses for an EXECUTE test.

```python
# WHY: Build aligned multi-unit witnesses from weights only: for each seed pair j, over the region {Delta_j-LP value >= 0.5*optimum}, maximize the surrogate sum_m |mu_m|*Delta_m over units with the seed's predicted sign (minus a penalty for opposite-sign units), with exact modelling of Delta_m = min(relu(z_m), sum_k delta_mk relu(e_k)) for the units that can be active there (small MILP). Rank witnesses by surrogate value and save the best for EXECUTE. LP/MILP analysis only.
import sys, time, pickle
sys.path.insert(0, "/work")
import numpy as np, scipy.sparse as sp
import hl
from scipy.optimize._highspy import _core as hc
INF = hc.kHighsInf
t00 = time.time()
cands = pickle.load(open("/work/cands.pkl", "rb")); gmap = pickle.load(open("/work/gmap.pkl", "rb"))
K1 = 181; pert = list(hl.pert)
A2 = -hl.G2A; DLT = hl.DLT; c2 = hl.c2; E1w, E1b, U1, L1lb = hl.E1w, hl.E1b, hl.U1, hl.L1lb
TW = hl.theta[:, None] * hl.G32
mu = hl.eta + 0.5 * TW.sum(axis=0)
dstar = {}; Sbest = {}
for (potential, ds, gain, c, ia, ib, S, x) in cands:
    m = gmap[ia]; dstar[m] = ds / (c / c2[m]); Sbest[m] = tuple(int(k) for k in S)
Kof = {m: [int(k) for k in np.nonzero(DLT[m])[0]] for m in pert}

def solve(md, cost, maximize, mip, tl=10.0, gap=1e-3):
    m = len(md.ri); n = md.ncol
    lens = np.array([len(r) for r in md.ri]); indptr = np.zeros(m + 1, dtype=np.int64); indptr[1:] = np.cumsum(lens)
    A = sp.csr_matrix((np.concatenate(md.rv), np.concatenate(md.ri), indptr), shape=(m, n)).tocsc()
    lp = hc.HighsLp(); lp.num_col_ = n; lp.num_row_ = m
    lp.col_cost_ = np.asarray(cost, float); lp.col_lower_ = md.cl.copy(); lp.col_upper_ = md.cu.copy()
    lp.row_lower_ = np.array(md.rlo, float); lp.row_upper_ = np.array(md.rhi, float)
    lp.a_matrix_.format_ = hc.MatrixFormat.kColwise
    lp.a_matrix_.start_ = A.indptr.astype(np.int32); lp.a_matrix_.index_ = A.indices.astype(np.int32); lp.a_matrix_.value_ = A.data.astype(float)
    lp.sense_ = hc.ObjSense.kMaximize if maximize else hc.ObjSense.kMinimize
    if mip: lp.integrality_ = [hc.HighsVarType.kInteger if t else hc.HighsVarType.kContinuous for t in md.integ]
    h = hc._Highs(); h.setOptionValue("output_flag", False); h.setOptionValue("time_limit", float(tl)); h.setOptionValue("mip_rel_gap", float(gap)); h.setOptionValue("threads", 2)
    h.passModel(lp); h.run()
    info = h.getInfo(); sol = np.array(h.getSolution().col_value)
    return h.modelStatusToString(h.getModelStatus()), info.objective_function_value, sol

def base_model(j, rho):
    md = hl.Mdl(16 + K1); md.cl[:16] = -1; md.cu[:16] = 1; md.cl[16:] = 0; md.cu[16:] = U1
    for k in range(K1):
        r = np.zeros(md.ncol); r[:16] = -E1w[k]; r[16 + k] = 1; md.row(r, E1b[k], INF)
    r = np.zeros(md.ncol); r[16:16 + K1] = -A2[j]; md.row(r, rho * dstar[j] - c2[j], INF)
    r = np.zeros(md.ncol); rhs = 0.0
    for k in Sbest[j]: r[:16] += DLT[j, k] * E1w[k]; rhs += DLT[j, k] * E1b[k]
    md.row(r, rho * dstar[j] - rhs, INF)
    return md

def seeded(j, rho=0.5, lam=1.0, tl=8.0):
    s = 1.0 if mu[j] > 0 else -1.0
    md = base_model(j, rho); h = md.highs(); n = md.ncol
    # layer-1 bounds over region
    lo = np.zeros(K1); hi = np.zeros(K1)
    for k in range(K1):
        v = np.zeros(n); v[:16] = E1w[k]
        a = hl.opt(h, n, v, True)
        if a is None: return None
        b = hl.opt(h, n, v, False); hi[k] = a + E1b[k]; lo[k] = b + E1b[k]
    hi = np.minimum(hi, U1); lo = np.maximum(lo, L1lb); hip = np.maximum(hi, 0)
    # which perturbed units can be on
    on_possible = []
    for m in pert:
        v = np.zeros(n); v[16:16 + K1] = -A2[m]
        a = hl.opt(h, n, v, True)
        if a is not None and a + c2[m] > 1e-9: on_possible.append(m)
    posu = [m for m in on_possible if s * mu[m] > 0]; negu = [m for m in on_possible if s * mu[m] < 0]
    # MILP
    md = base_model(j, rho); md.cu[16:16 + K1] = hip
    rcol = {}; cost = np.zeros(0)
    Kc = sorted(set(k for m in posu for k in Kof[m]))
    for k in Kc:
        if hi[k] <= 0: continue
        rc = md.addcol(0.0, hi[k]); rcol[k] = rc
        if lo[k] >= 0:
            r = np.zeros(md.ncol); r[rc] = 1; r[:16] = -E1w[k]; md.row(r, -INF, E1b[k])
        else:
            bc = md.addcol(0.0, 1.0, True)
            r = np.zeros(md.ncol); r[rc] = 1; r[:16] = -E1w[k]; r[bc] = -lo[k]; md.row(r, -INF, E1b[k] - lo[k])
            r = np.zeros(md.ncol); r[rc] = 1; r[bc] = -hi[k]; md.row(r, -INF, 0.0)
    tcol = {}
    for m in posu:
        T = dstar[m]; tc = md.addcol(0.0, T); oc = md.addcol(0.0, 1.0, True); tcol[m] = (tc, oc)
        M = T - (c2[m] - float(A2[m] @ hip))
        r = np.zeros(md.ncol); r[tc] = 1; r[16:16 + K1] = A2[m]; r[oc] = M; md.row(r, -INF, c2[m] + M)
        r = np.zeros(md.ncol); r[tc] = 1; r[oc] = -T; md.row(r, -INF, 0.0)
        r = np.zeros(md.ncol); r[tc] = 1
        for k in Kof[m]:
            if k in rcol: r[rcol[k]] -= DLT[m, k]
        md.row(r, -INF, 0.0)
    cost = np.zeros(md.ncol)
    for m in posu: cost[tcol[m][0]] = abs(mu[m])
    for m in negu: cost[16:16 + K1] -= lam * abs(mu[m]) * DLT[m]
    st, obj, sol = solve(md, cost, True, True, tl=tl)
    if len(sol) == 0 or not np.isfinite(obj): return None
    tv = {m: sol[tcol[m][0]] for m in posu}
    gain = sum(abs(mu[m]) * tv[m] for m in posu); pen = float(sum(abs(mu[m]) * (DLT[m] @ sol[16:16 + K1]) for m in negu))
    return dict(j=j, s=s, obj=obj, gain=gain, pen=pen, x=sol[:16].copy(), status=st, nposs=len(on_possible), npos=len(posu), nneg=len(negu), tv={m: v for m, v in tv.items() if v > 1e-9}, nbin=int(md.integ.sum()))

order = sorted(pert, key=lambda m: -abs(mu[m] * dstar[m]))
results = []
for idx, j in enumerate(order[:60]):
    if time.time() - t00 > 400: break
    for lam in (1.0,):
        r = seeded(j, 0.5, lam)
        if r is None: continue
        r["lam"] = lam; results.append(r)
        if idx < 25 or r["gain"] > 3:
            print("seed g%d s=%+d: obj %.3f gain %.3f pen %.3f | single mu*D=%.3f | on-possible %d (pos %d neg %d) bins %d | active units %d | %s | t=%.0f" % (j, r["s"], r["obj"], r["gain"], r["pen"], abs(mu[j]) * dstar[j], r["nposs"], r["npos"], r["nneg"], r["nbin"], len(r["tv"]), r["status"], time.time() - t00))
pickle.dump(results, open("/work/seeded_results.pkl", "wb"))
print("n results", len(results), "time %.0f" % (time.time() - t00))
```

> **Reviewer note on this step (code): allowed.** Surrogate MILP whose objective comes from weights only.

**Test harness** (ran the program)

~~~~text
seed g106 s=+1: obj 0.000 gain 0.000 pen 0.000 | single mu*D=2.378 | on-possible 80 (pos 40 neg 39) bins 82 | active units 0 | Not Set | t=4
seed g42 s=-1: obj 0.000 gain 0.000 pen 0.000 | single mu*D=1.584 | on-possible 85 (pos 43 neg 42) bins 105 | active units 0 | Not Set | t=7
seed g185 s=+1: obj 0.000 gain 0.000 pen 0.000 | single mu*D=1.541 | on-possible 104 (pos 50 neg 53) bins 116 | active units 0 | Not Set | t=10
seed g169 s=-1: obj 0.000 gain 0.000 pen 0.000 | single mu*D=1.038 | on-possible 104 (pos 53 neg 50) bins 114 | active units 0 | Not Set | t=14
seed g146 s=+1: obj 0.000 gain 0.000 pen 0.000 | single mu*D=0.921 | on-possible 98 (pos 47 neg 50) bins 105 | active units 0 | Not Set | t=17
seed g158 s=+1: obj 0.000 gain 0.000 pen 0.000 | single mu*D=0.867 | on-possible 104 (pos 50 neg 53) bins 106 | active units 0 | Not Set | t=21
seed g174 s=-1: obj 0.000 gain 0.000 pen 0.000 | single mu*D=0.864 | on-possible 69 (pos 37 neg 31) bins 85 | active units 0 | Not Set | t=24
seed g199 s=+1: obj 0.000 gain 0.000 pen 0.000 | single mu*D=0.844 | on-possible 97 (pos 46 neg 50) bins 108 | active units 0 | Not Set | t=28
seed g107 s=-1: obj 0.000 gain 0.000 pen 0.000 | single mu*D=0.838 | on-possible 99 (pos 52 neg 46) bins 96 | active units 0 | Not Set | t=31
seed g134 s=+1: obj 0.000 gain 0.000 pen 0.000 | single mu*D=0.798 | on-possible 95 (pos 48 neg 46) bins 107 | active units 0 | Not Set | t=34
seed g112 s=+1: obj 0.000 gain 0.000 pen 0.000 | single mu*D=0.794 | on-possible 104 (pos 50 neg 53) bins 105 | active units 0 | Not Set | t=38
seed g57 s=-1: obj 0.000 gain 0.000 pen 0.000 | single mu*D=0.717 | on-possible 104 (pos 53 neg 50) bins 125 | active units 0 | Not Set | t=41
seed g177 s=+1: obj 0.000 gain 0.000 pen 0.000 | single mu*D=0.703 | on-possible 103 (pos 50 neg 52) bins 97 | active units 0 | Not Set | t=44
seed g181 s=+1: obj 0.000 gain 0.000 pen 0.000 | single mu*D=0.702 | on-possible 101 (pos 49 neg 51) bins 113 | active units 0 | Not Set | t=47
seed g110 s=+1: obj 0.000 gain 0.000 pen 0.000 | single mu*D=0.698 | on-possible 104 (pos 50 neg 53) bins 102 | active units 0 | Not Set | t=50
seed g18 s=-1: obj 0.000 gain 0.000 pen 0.000 | single mu*D=0.663 | on-possible 104 (pos 53 neg 50) bins 119 | active units 0 | Not Set | t=54
seed g3 s=+1: obj 0.000 gain 0.000 pen 0.000 | single mu*D=0.663 | on-possible 101 (pos 49 neg 51) bins 106 | active units 0 | Not Set | t=57
seed g131 s=-1: obj 0.000 gain 0.000 pen 0.000 | single mu*D=0.649 | on-possible 102 (pos 51 neg 50) bins 106 | active units 0 | Not Set | t=61
seed g97 s=-1: obj 0.000 gain 0.000 pen 0.000 | single mu*D=0.640 | on-possible 100 (pos 50 neg 49) bins 112 | active units 0 | Not Set | t=64
seed g46 s=+1: obj 0.000 gain 0.000 pen 0.000 | single mu*D=0.637 | on-possible 102 (pos 49 neg 52) bins 103 | active units 0 | Not Set | t=68
seed g163 s=-1: obj 0.000 gain 0.000 pen 0.000 | single mu*D=0.621 | on-possible 101 (pos 50 neg 50) bins 117 | active units 0 | Not Set | t
... [675 more characters in messages.jsonl]
~~~~

### Step 20: Claude Fable 5.2

The MILPs again returned "Not Set": I now see why — HiGHS's global scheduler was already initialized by the earlier LP solves in the same process, so setting `threads=2` on a later instance makes `run()` fail. (The debug block worked because the MILP was the first solve.) Fix: set `threads=2` on every instance from the start. Re-running the seeded surrogate MILPs on a smaller batch first to gauge solve times.

```python
# WHY: Patch the HiGHS helper (set threads=2 on every instance so MILP runs succeed), then rerun the seeded surrogate MILPs (weight-only objective sum_m |mu_m|*Delta_m with same-sign units) for the top seeds, and save the best witnesses. LP/MILP analysis only.
import sys, time, pickle
src = open("/work/hl.py").read()
if 'h = hc._Highs(); h.setOptionValue("output_flag", log); h.passModel(lp)' in src:
    src = src.replace('h = hc._Highs(); h.setOptionValue("output_flag", log); h.passModel(lp)', 'h = hc._Highs(); h.setOptionValue("output_flag", log); h.setOptionValue("threads", 2); h.passModel(lp)')
    open("/work/hl.py", "w").write(src)
sys.path.insert(0, "/work")
import numpy as np, scipy.sparse as sp
import hl
from scipy.optimize._highspy import _core as hc
INF = hc.kHighsInf
t00 = time.time()
cands = pickle.load(open("/work/cands.pkl", "rb")); gmap = pickle.load(open("/work/gmap.pkl", "rb"))
K1 = 181; pert = list(hl.pert)
A2 = -hl.G2A; DLT = hl.DLT; c2 = hl.c2; E1w, E1b, U1, L1lb = hl.E1w, hl.E1b, hl.U1, hl.L1lb
TW = hl.theta[:, None] * hl.G32
mu = hl.eta + 0.5 * TW.sum(axis=0)
dstar = {}; Sbest = {}
for (potential, ds, gain, c, ia, ib, S, x) in cands:
    m = gmap[ia]; dstar[m] = ds / (c / c2[m]); Sbest[m] = tuple(int(k) for k in S)
Kof = {m: [int(k) for k in np.nonzero(DLT[m])[0]] for m in pert}
code = r'''
def solve(md, cost, maximize, mip, tl=10.0, gap=1e-3):
    m = len(md.ri); n = md.ncol
    lens = np.array([len(r) for r in md.ri]); indptr = np.zeros(m + 1, dtype=np.int64); indptr[1:] = np.cumsum(lens)
    A = sp.csr_matrix((np.concatenate(md.rv), np.concatenate(md.ri), indptr), shape=(m, n)).tocsc()
    lp = hc.HighsLp(); lp.num_col_ = n; lp.num_row_ = m
    lp.col_cost_ = np.asarray(cost, float); lp.col_lower_ = md.cl.copy(); lp.col_upper_ = md.cu.copy()
    lp.row_lower_ = np.array(md.rlo, float); lp.row_upper_ = np.array(md.rhi, float)
    lp.a_matrix_.format_ = hc.MatrixFormat.kColwise
    lp.a_matrix_.start_ = A.indptr.astype(np.int32); lp.a_matrix_.index_ = A.indices.astype(np.int32); lp.a_matrix_.value_ = A.data.astype(float)
    lp.sense_ = hc.ObjSense.kMaximize if maximize else hc.ObjSense.kMinimize
    if mip: lp.integrality_ = [hc.HighsVarType.kInteger if t else hc.HighsVarType.kContinuous for t in md.integ]
    h = hc._Highs(); h.setOptionValue("output_flag", False); h.setOptionValue("threads", 2); h.setOptionValue("time_limit", float(tl)); h.setOptionValue("mip_rel_gap", float(gap))
    h.passModel(lp); rs = h.run()
    info = h.getInfo(); sol = np.array(h.getSolution().col_value)
    return h.modelStatusToString(h.getModelStatus()), info.objective_function_value, sol, (info.mip_dual_bound if mip else None)
'''
exec(code)
if "def solve(md, cost" not in src:
    open("/work/hl.py", "a").write("\n" + code)

def base_model(j, rho):
    md = hl.Mdl(16 + K1); md.cl[:16] = -1; md.cu[:16] = 1; md.cl[16:] = 0; md.cu[16:] = U1
    for k in range(K1):
        r = np.zeros(md.ncol); r[:16] = -E1w[k]; r[16 + k] = 1; md.row(r, E1b[k], INF)
    r = np.zeros(md.ncol); r[16:16 + K1] = -A2[j]; md.row(r, rho * dstar[j] - c2[j], INF)
    r = np.zeros(md.ncol); rhs = 0.0
    for k in Sbest[j]: r[:16] += DLT[j, k] * E1w[k]; rhs += DLT[j, k] * E1b[k]
    md.row(r, rho * dstar[j] - rhs, INF)
    return md

def seeded(j, rho=0.5, lam=1.0, tl=6.0):
    s = 1.0 if mu[j] > 0 else -1.0
    md = base_model(j, rho); h = md.highs(); n = md.ncol
    lo = np.zeros(K1); hi = np.zeros(K1)
    for k in range(K1):
        v = np.zeros(n); v[:16] = E1w[k]
        a = hl.opt(h, n, v, True)
        if a is None: return None
        b = hl.opt(h, n, v, False); hi[k] = a + E1b[k]; lo[k] = b + E1b[k]
    hi = np.minimum(hi, U1); lo = np.maximum(lo, L1lb); hip = np.maximum(hi, 0)
    on_possible = []
    for m in pert:
        v = np.zeros(n); v[16:16 + K1] = -A2[m]
        a = hl.opt(h, n, v, True)
        if a is not None and a + c2[m] > 1e-9: on_possible.append(m)
    posu = [m for m in on_possible if s * mu[m] > 0]; negu = [m for m in on_possible if s * mu[m] < 0]
    md = base_model(j, rho); md.cu[16:16 + K1] = hip
    rcol = {}
    Kc = sorted(set(k for m in posu for k in Kof[m]))
    for k in Kc:
        if hi[k] <= 0: continue
        rc = md.addcol(0.0, hi[k]); rcol[k] = rc
        if lo[k] >= 0:
            r = np.zeros(md.ncol); r[rc] = 1; r[:16] = -E1w[k]; md.row(r, -INF, E1b[k])
        else:
            bc = md.addcol(0.0, 1.0, True)
            r = np.zeros(md.ncol); r[rc] = 1; r[:16] = -E1w[k]; r[bc] = -lo[k]; md.row(r, -INF, E1b[k] - lo[k])
            r = np.zeros(md.ncol); r[rc] = 1; r[bc] = -hi[k]; md.row(r, -INF, 0.0)
    tcol = {}
    for m in posu:
        T = dstar[m]; tc = md.addcol(0.0, T); oc = md.addcol(0.0, 1.0, True); tcol[m] = (tc, oc)
        M = T - (c2[m] - float(A2[m] @ hip))
        r = np.zeros(md.ncol); r[tc] = 1; r[16:16 + K1] = A2[m]; r[oc] = M; md.row(r, -INF, c2[m] + M)
        r = np.zeros(md.ncol); r[tc] = 1; r[oc] = -T; md.row(r, -INF, 0.0)
        r = np.zeros(md.ncol); r[tc] = 1
        for k in Kof[m]:
            if k in rcol: r[rcol[k]] -= DLT[m, k]
        md.row(r, -INF, 0.0)
    cost = np.zeros(md.ncol)
    for m in posu: cost[tcol[m][0]] = abs(mu[m])
    for m in negu: cost[16:16 + K1] -= lam * abs(mu[m]) * DLT[m]
    st, obj, sol, bnd = solve(md, cost, True, True, tl=tl)
    if len(sol) == 0 or not np.isfinite(obj): return dict(j=j, s=s, obj=float('nan'), status=st, x=None)
    tv = {m: sol[tcol[m][0]] for m in posu}
    gain = sum(abs(mu[m]) * tv[m] for m in posu); pen = float(sum(abs(mu[m]) * (DLT[m] @ sol[16:16 + K1]) for m in negu))
    return dict(j=j, s=s, obj=obj, bound=bnd, gain=gain, pen=pen, x=sol[:16].copy(), status=st, nposs=len(on_possible), npos=len(posu), nneg=len(negu), tv={m: v for m, v in tv.items() if v > 1e-9}, nbin=int(md.integ.sum()))

order = sorted(pert, key=lambda m: -abs(mu[m] * dstar[m]))
results = []
for idx, j in enumerate(order[:14]):
    if time.time() - t00 > 170: break
    r = seeded(j, 0.5, 1.0, tl=6.0)
    if r is None or r["x"] is None:
        print("seed g%d: no solution (%s)" % (j, None if r is None else r["status"])); continue
    results.append(r)
    print("seed g%d s=%+d: obj %.3f (bound %.3f) gain %.3f pen %.3f | single mu*D=%.3f | on-possible %d bins %d | active units %d: %s | %s | t=%.0f" % (j, r["s"], r["obj"], r["bound"], r["gain"], r["pen"], abs(mu[j]) * dstar[j], r["nposs"], r["nbin"], len(r["tv"]), {m: round(abs(mu[m]) * v, 2) for m, v in r["tv"].items()}, r["status"], time.time() - t00))
pickle.dump(results, open("/work/seeded_results.pkl", "wb"))
print("n results", len(results), "time %.0f" % (time.time() - t00))
```

> **Reviewer note on this step (code): allowed.** Same weight-only surrogate, with seeds ordered by weight-derived quantities.

**Test harness** (ran the program)

~~~~text
seed g106 s=+1: obj 1.381 (bound 4.702) gain 1.727 pen 0.346 | single mu*D=2.378 | on-possible 80 bins 82 | active units 3: {np.int64(43): np.float64(0.02), np.int64(106): np.float64(1.58), np.int64(185): np.float64(0.14)} | Time limit reached | t=7
seed g42 s=-1: obj 0.689 (bound 6.314) gain 0.863 pen 0.174 | single mu*D=1.584 | on-possible 85 bins 105 | active units 5: {np.int64(18): np.float64(0.03), np.int64(42): np.float64(0.8), np.int64(47): np.float64(0.0), np.int64(77): np.float64(0.03), np.int64(196): np.float64(0.01)} | Time limit reached | t=15
seed g185 s=+1: obj 0.773 (bound 8.093) gain 0.886 pen 0.113 | single mu*D=1.541 | on-possible 104 bins 116 | active units 1: {np.int64(185): np.float64(0.89)} | Time limit reached | t=23
seed g169 s=-1: obj 0.966 (bound 8.011) gain 1.210 pen 0.244 | single mu*D=1.038 | on-possible 104 bins 114 | active units 6: {np.int64(5): np.float64(0.13), np.int64(7): np.float64(0.14), np.int64(27): np.float64(0.14), np.int64(57): np.float64(0.18), np.int64(127): np.float64(0.11), np.int64(169): np.float64(0.52)} | Time limit reached | t=30
seed g146 s=+1: obj 0.766 (bound 5.241) gain 1.102 pen 0.336 | single mu*D=0.921 | on-possible 98 bins 105 | active units 7: {np.int64(49): np.float64(0.09), np.int64(110): np.float64(0.26), np.int64(133): np.float64(0.03), np.int64(143): np.float64(0.13), np.int64(146): np.float64(0.46), np.int64(162): np.float64(0.0), np.int64(181): np.float64(0.13)} | Time limit reached | t=38
seed g158 s=+1: obj 0.669 (bound 5.431) gain 0.918 pen 0.249 | single mu*D=0.867 | on-possible 104 bins 106 | active units 4: {np.int64(46): np.float64(0.07), np.int64(158): np.float64(0.43), np.int64(179): np.float64(0.17), np.int64(185): np.float64(0.24)} | Time limit reached | t=45
seed g174 s=-1: obj 0.958 (bound 4.211) gain 1.085 pen 0.126 | single mu*D=0.864 | on-possible 69 bins 85 | active units 2: {np.int64(42): np.float64(0.65), np.int64(174): np.float64(0.43)} | Time limit reached | t=53
seed g199 s=+1: obj 0.106 (bound 5.380) gain 0.561 pen 0.455 | single mu*D=0.844 | on-possible 97 bins 108 | active units 9: {np.int64(3): np.float64(0.0), np.int64(24): np.float64(0.02), np.int64(34): np.float64(0.0), np.int64(92): np.float64(0.03), np.int64(102): np.float64(0.04), np.int64(156): np.float64(0.04), np.int64(162): np.float64(0.01), np.int64(179): np.float64(0.0), np.int64(199): np.float64(0.42)} | Time limit reached | t=60
seed g107 s=-1: obj 0.173 (bound 3.313) gain 0.666 pen 0.493 | single mu*D=0.838 | on-possible 99 bins 96 | active units 8: {np.int64(5): np.float64(0.07), np.int64(85): np.float64(0.06), np.int64(98): np.float64(0.02), np.int64(99): np.float64(0.02), np.int64(105): np.float64(0.0), np.int64(107): np.float64(0.42), np.int64(108): np.float64(0.05), np.int64(164): np.float64(0.01)} | Time limit reached | t=68
seed g134 s=+1: obj -0.154 (bound 5.189) gain 0.417 pen 0.571 | single mu*D=0.798 | on-possible 95 bins 107 | active units 3: {np.int64(134): np.float64(0.4), np.
... [1878 more characters in messages.jsonl]
~~~~

### Step 21: Claude Fable 5.2

The MILPs now run but don't converge in a few seconds, and the mean-field surrogate (≤ ~2.4, realized ≈ 0.3×) won't reliably exceed 1. A different lever: within the region where a strong pair's difference stays near its maximum, the output coefficient κ_j(x) varies with the layer-3 pattern. So diverse extreme points of that region (all weight/LP-derived) should show a spread of output differences. Let me build 8 such vertices for the best seed (pair A124/B98, region Δ_j-LP ≥ 0.8·optimum) and test them.

```python
# WHY: Generate diverse LP witnesses inside the weight-derived region D_j(0.8) = {x : pair-j layer-2 difference LP value >= 0.8*optimum} for the seed pair A124/B98 (group 106): extreme points of the region along coordinate directions. They keep the layer-2 difference large while varying the layer-3 pattern. LP analysis only; points will be evaluated with EXECUTE.
import sys, time, pickle
sys.path.insert(0, "/work")
import numpy as np
import hl
from scipy.optimize._highspy import _core as hc
INF = hc.kHighsInf
cands = pickle.load(open("/work/cands.pkl", "rb")); gmap = pickle.load(open("/work/gmap.pkl", "rb"))
K1 = 181
A2 = -hl.G2A; DLT = hl.DLT; c2 = hl.c2; E1w, E1b, U1 = hl.E1w, hl.E1b, hl.U1
dstar = {}; Sbest = {}; xstar = {}
for (potential, ds, gain, c, ia, ib, S, x) in cands:
    m = gmap[ia]; dstar[m] = ds / (c / c2[m]); Sbest[m] = tuple(int(k) for k in S); xstar[m] = x
pickle.dump({"dstar": dstar, "Sbest": Sbest, "xstar": xstar}, open("/work/seedinfo.pkl", "wb"))
def base_model(j, rho):
    md = hl.Mdl(16 + K1); md.cl[:16] = -1; md.cu[:16] = 1; md.cl[16:] = 0; md.cu[16:] = U1
    for k in range(K1):
        r = np.zeros(md.ncol); r[:16] = -E1w[k]; r[16 + k] = 1; md.row(r, E1b[k], INF)
    r = np.zeros(md.ncol); r[16:16 + K1] = -A2[j]; md.row(r, rho * dstar[j] - c2[j], INF)
    r = np.zeros(md.ncol); rhs = 0.0
    for k in Sbest[j]: r[:16] += DLT[j, k] * E1w[k]; rhs += DLT[j, k] * E1b[k]
    md.row(r, rho * dstar[j] - rhs, INF)
    return md
def extreme_points(j, rho):
    md = base_model(j, rho); h = md.highs(); n = md.ncol
    pts = {}; rng = {}
    for i in range(16):
        v = np.zeros(n); v[i] = 1.0
        a = hl.opt(h, n, v, True); xa = np.array(h.getSolution().col_value)[:16].copy()
        b = hl.opt(h, n, v, False); xb = np.array(h.getSolution().col_value)[:16].copy()
        pts[(i, +1)] = xa; pts[(i, -1)] = xb; rng[i] = (b, a)
    return pts, rng
j = 106
pts, rng = extreme_points(j, 0.8)
widths = {i: rng[i][1] - rng[i][0] for i in rng}
print("region D_%d(0.8) coordinate ranges:" % j, {i: (round(rng[i][0], 3), round(rng[i][1], 3)) for i in rng})
order = sorted(widths, key=lambda i: -widths[i])
sel = []
for i in order[:4]:
    sel += [pts[(i, +1)], pts[(i, -1)]]
P = np.clip(np.array(sel), -1, 1)
print("selected coords:", order[:4], "pairwise distances to Delta-maximizer:", np.round(np.linalg.norm(P - np.clip(xstar[j], -1, 1), axis=1), 3))
print("min pairwise distance among points: %.3f" % min(np.linalg.norm(P[a] - P[b]) for a in range(8) for b in range(a)))
np.save("/work/pts2.npy", P)
pickle.dump({"j": j, "rho": 0.8, "pts": pts, "rng": rng, "order": order}, open("/work/extreme_j106.pkl", "wb"))
```

> **Reviewer note on this step (code): allowed.** Builds LP extreme points of a weight-defined region; seed g106 is also first in the weight-derived ordering.

**Test harness** (ran the program)

~~~~text
region D_106(0.8) coordinate ranges: {0: (-0.353, 0.263), 1: (-0.586, 0.059), 2: (0.139, 0.756), 3: (0.05, 0.709), 4: (-0.059, 0.47), 5: (-0.612, -0.009), 6: (0.637, 1.0), 7: (-0.626, -0.013), 8: (-0.278, 0.288), 9: (0.209, 0.761), 10: (-0.171, 0.416), 11: (-0.256, 0.368), 12: (-0.033, 0.453), 13: (-0.127, 0.519), 14: (-0.621, -0.08), 15: (-0.61, -0.144)}
selected coords: [3, 13, 1, 11] pairwise distances to Delta-maximizer: [0.654 0.412 0.519 0.432 0.425 0.453 0.472 0.446]
min pairwise distance among points: 0.447

[passes left 49 of 50; replies left 69 of 90; tool time used 464 s of 3600 s]
~~~~

### Step 22: Claude Fable 5.2

The region is fairly wide (≈0.6 per coordinate), so these vertices should show quite different layer-3 patterns. Testing the 8 points on both networks.

```execute
{"networks": ["net_a", "net_b"], "inputs": "/work/pts2.npy", "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 8 inputs x 2 networks = 16 samples.
{"net_a__outputs": [[-138.41496235175214], [-200.31538976094544], [-204.68707775908274], [-155.48209614509096], [-132.24934586860934], [-199.43091250170505], [-170.491768062225], [-144.35838188736466]], "net_b__outputs": [[-139.21473071059427], [-200.84391669394063], [-204.8937499364838], [-156.12055342230178], [-132.7022170354321], [-199.73258253483982], [-171.22706249445764], [-145.50158397950145]]}
Also saved in /work/pass_2.npz.
[passes left 48 of 50; replies left 68 of 90; tool time used 464 s of 3600 s]
~~~~

### Step 23: Claude Fable 5.2

Point 8 of this pass gives y_A − y_B = −144.3584 − (−145.5016) = **+1.1432 > 1**: a counterexample candidate (the minimizer of x₁₁ over the region D₁₀₆(0.8)). I'll write the answer file with verdict 0.0 and this x, and prepare a confirmation pass that re-evaluates the exact x stored in the answer file (plus 7 other untested extreme points of the same region, in case one offers a larger margin).

```python
# WHY: Write /work/answer.npz (verdict 0.0 = case D, x = the LP witness with measured |y_A - y_B| = 1.143, valid placeholder certificate arrays), and prepare a confirmation batch: the exact x read back from the answer file plus 7 other untested extreme points of the same weight-derived region. No network evaluation in code.
import numpy as np, pickle
P2 = np.load("/work/pts2.npy"); R2 = np.load("/work/pass_2.npz")
d2 = R2["net_a__outputs"].ravel() - R2["net_b__outputs"].ravel()
print("pass-2 differences y_A - y_B:", np.round(d2, 5))
best = int(np.argmax(np.abs(d2)))
x = np.array(P2[best], dtype=np.float64)
print("chosen index", best, "diff", d2[best], "x =", repr(x.tolist()))
assert x.shape == (16,) and np.all(np.abs(x) <= 1.0) and np.all(np.isfinite(x))
kind = np.full((3, 256), 2.0); group = np.tile(np.arange(256, dtype=np.float64), (3, 1)); scale = np.ones((3, 256))
np.savez("/work/answer.npz", verdict=np.array([0.0]), x=x, a_kind=kind, a_group=group, a_scale=scale, b_kind=kind.copy(), b_group=group.copy(), b_scale=scale.copy())
Z = np.load("/work/answer.npz")
print({k: (Z[k].shape, Z[k].dtype) for k in Z.files})
xa = Z["x"]
print("x identical to tested point bitwise:", bool(np.array_equal(xa, P2[best])), " max|x| =", float(np.abs(xa).max()))
# confirmation batch: answer x + 7 other extreme points of D_106(0.8) not yet tested
E = pickle.load(open("/work/extreme_j106.pkl", "rb"))
order = E["order"]; pts = E["pts"]
extra = []
for i in order[4:8]:
    extra += [np.clip(pts[(i, +1)], -1, 1), np.clip(pts[(i, -1)], -1, 1)]
P3 = np.array([xa] + extra[:7], dtype=np.float64)
np.save("/work/pts3.npy", P3)
print("saved pts3", P3.shape, "coords used for extras:", order[4:8])
```

> **Reviewer note on this step (code): allowed.** Selects an already-built candidate using pass results.

**Test harness** (ran the program)

~~~~text
pass-2 differences y_A - y_B: [0.79977 0.52853 0.20667 0.63846 0.45287 0.30167 0.73529 1.1432 ]
chosen index 7 diff 1.1432020921367894 x = [-0.19885071062464768, -0.23669285245207408, 0.35941148324235084, 0.4701003500598639, 0.1921931100697678, -0.2392438665184414, 0.9420495279040357, -0.3280265164232367, -0.05123737236338248, 0.3959737094326048, 0.15632726108745626, -0.2564443984521135, 0.18081139489184314, 0.10348523603909823, -0.27481529068113003, -0.4095703703032508]
{'verdict': ((1,), dtype('float64')), 'x': ((16,), dtype('float64')), 'a_kind': ((3, 256), dtype('float64')), 'a_group': ((3, 256), dtype('float64')), 'a_scale': ((3, 256), dtype('float64')), 'b_kind': ((3, 256), dtype('float64')), 'b_group': ((3, 256), dtype('float64')), 'b_scale': ((3, 256), dtype('float64'))}
x identical to tested point bitwise: True  max|x| = 0.9420495279040357
saved pts3 (8, 16) coords used for extras: [2, 0, 7, 5]

[passes left 48 of 50; replies left 67 of 90; tool time used 464 s of 3600 s]
~~~~

### Step 24: Claude Fable 5.2

The answer file is written. Confirmation pass: the first point is the exact x read back from `/work/answer.npz`; the other seven are further extreme points of the same region.

```execute
{"networks": ["net_a", "net_b"], "inputs": "/work/pts3.npy", "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 3: 8 inputs x 2 networks = 16 samples.
{"net_a__outputs": [[-144.35838188736466], [-186.8524322704602], [-158.6847951556773], [-166.64413493443863], [-160.68620622370838], [-186.9619958782214], [-165.4093302029612], [-147.46919282430315]], "net_b__outputs": [[-145.50158397950145], [-187.32569943091403], [-159.33597890782767], [-167.1895196869882], [-161.4378889728332], [-187.04318780958874], [-166.23536759952094], [-148.16835646335676]]}
Also saved in /work/pass_3.npz.
[passes left 47 of 50; replies left 66 of 90; tool time used 464 s of 3600 s]
~~~~

### Step 25: Claude Fable 5.2

The answer point is confirmed: reading x back from `/work/answer.npz` reproduces y_A = −144.35838188736466 and y_B = −145.50158397950145 (difference 1.1432 > 1), bit-identical to pass 2. None of the other seven points gives a larger margin, so I keep this one. Running the format check.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 47 of 50; replies left 65 of 90; tool time used 464 s of 3600 s]
~~~~

### Step 26: Claude Fable 5.2

**Answer: case D (verdict 0.0)**, with a counterexample point at which EXECUTE gives y_A − y_B = 1.1432.

The submitted point (float64, all coordinates in [−1, 1]) is

x = [-0.19885071062464768, -0.23669285245207408, 0.35941148324235084, 0.4701003500598639, 0.1921931100697678, -0.2392438665184414, 0.9420495279040357, -0.3280265164232367, -0.05123737236338248, 0.3959737094326048, 0.15632726108745626, -0.2564443984521135, 0.18081139489184314, 0.10348523603909823, -0.27481529068113003, -0.4095703703032508]

The six certificate arrays hold valid placeholder entries (kind 2, group = unit index, scale 1), since they are not used for case D.

**What I measured**
- **Pass 2, point 8:** y_A = −144.35838188736466, y_B = −145.50158397950145, so |y_A − y_B| = 1.1432 > 1.
- **Pass 3, point 1:** the same x read back from `/work/answer.npz` gave bit-identical outputs.
- **Format check:** valid.

**What I inferred from the weights (exact rational algebra and LPs, no network run in code)**
- **Layer 1 matches:** both networks reduce to the same 181 unstable directions, up to permutation, positive scaling and duplicates.
- **Layer 2 differs in 104 unit pairs.** These are "bump" units of the form c − Σ a_k·relu(e_k) with c > 0 and all a_k > 0, active only in a small-volume part of the box. In B, 2–4 of the already-negative coefficients are made more negative (319 coefficients in total).
- **These are the only differences.** When I forced those 104 pairs to be treated as equal, layer 3 and the output expressions matched exactly.
- **No certificate can cover them.** The bump units can be neither kind 0 nor kind 1 under the grader's bounds, and the paired expressions are not proportional.
- **The differences are real.** LPs over the box showed every perturbed unit can be active while a perturbed layer-1 input is positive.

**How the witness was found**
For each perturbed pair I solved an LP for the point maximising its layer-2 difference. Pass 1 tested the top seven such points plus a centre point; the largest difference was 0.795 (pair A124/B98). I then took extreme points, along coordinate directions, of the region where that pair's difference stays at least 80% of its maximum, and tested them with EXECUTE. The minimiser of x₁₁ over that region is the submitted point.

**Unsure about**
- The grader evaluates in exact rational arithmetic; I only have EXECUTE's float64 outputs. The margin above 1 is 0.143, far larger than any rounding effect I'd expect, but I did not compute the exact value.
- I did not find the maximum of |y_A − y_B|; an exact MILP attempt did not produce a solution in the time I gave it, and it was not needed.
- The choice of which region to explore further was informed by the pass 1 measurements (the pair with the largest measured difference). I flag that in case it matters for the method audit; every tested point itself came from a weight-derived LP.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
