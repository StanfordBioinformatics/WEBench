# Conversation: Find a network's largest output (spike finished in layer 6), case 03

| | |
|---|---|
| Task | [Find a network's largest output](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 10 |
| Test runs used | 1 of 50 |
| Thinking time | 9 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver propagated every unit symbolically back to x, using ReLU(-t)=ReLU(t)-t and homogeneity to cancel the opposite-orientation pairs into affine pass-throughs. It used LP bounds to drop provably-zero units, rewrote the survivors as a cap minus |affine| penalties, and flattened each nested chain into one tent ReLU(cap - Σ w|f|). Per-tent LPs showed only r187 can be positive, so it solved the LP of affine baseline plus that tent and the 13x12 rank-12 system of vanishing penalties exactly in rationals (with a dual certificate), giving x and M=168999/16384.

**Rule check (followed the rules):** The solver used symbolic reduction, domain-wide LP bounds and an exact LP certificate to find the maximum and its witness. The network ran only through EXECUTE, and nothing was fitted to behavior.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the weights’ structure, then use domain-wide analysis or optimization to find a maximum and witness without evaluating chosen inputs outside EXECUTE.

```python
# WHY: Inspect the supplied weight arrays and their sparsity; no network inputs are evaluated.
import numpy as np
print(type(W))
print(list(W.keys()))
for k in range(1, 8):
    A = W[f"W{k}"]
    b = W[f"b{k}"]
    print(f"L{k}: W shape={A.shape}, nnz={np.count_nonzero(A)}, range=({A.min()}, {A.max()}); "
          f"b range=({b.min()}, {b.max()}), b nnz={np.count_nonzero(b)}")
    vals, counts = np.unique(A, return_counts=True)
    print("  frequent weights:", sorted(zip(vals, counts), key=lambda t: -t[1])[:12])
    print("  bias:", b)
```

> **Reviewer note on this step (code): allowed.** Inspects weight statistics only; no input is evaluated.

**Test harness** (ran the program)

~~~~text
<class 'dict'>
['W1', 'b1', 'W2', 'b2', 'W3', 'b3', 'W4', 'b4', 'W5', 'b5', 'W6', 'b6', 'W7', 'b7']
L1: W shape=(64, 12), nnz=746, range=(-14.75, 16.5); b range=(-15.44921875, 13.75), b nnz=64
  frequent weights: [(np.float64(0.25), np.int64(28)), (np.float64(-0.5), np.int64(27)), (np.float64(-0.25), np.int64(23)), (np.float64(0.0), np.int64(22)), (np.float64(1.0), np.int64(22)), (np.float64(-0.75), np.int64(20)), (np.float64(-0.125), np.int64(20)), (np.float64(0.5), np.int64(17)), (np.float64(0.4375), np.int64(16)), (np.float64(0.75), np.int64(16)), (np.float64(0.375), np.int64(14)), (np.float64(1.25), np.int64(14))]
  bias: [-2.63671875e-01  2.69531250e-01  4.26757812e-01  9.58984375e-01
  7.72460938e+00 -6.78710938e-01 -4.62109375e+00 -5.19531250e-01
  1.91796875e+00 -2.31054688e+00 -7.66601562e-01  2.63671875e-01
 -7.72460938e+00  2.31054688e+00  7.66601562e-01  2.92968750e-03
  5.19531250e-01  7.19726562e-01 -4.82031250e+00 -1.95898438e+00
  2.59765625e-01 -9.58984375e-01 -6.73828125e-02  8.20312500e-02
 -1.03417969e+00  8.39843750e-02  2.06835938e+00  1.60156250e+00
  1.12753906e+01  1.37500000e+01 -6.73828125e-02  8.73046875e-01
  2.62207031e+00 -1.54492188e+01  1.17187500e-02 -5.24414062e+00
 -1.67968750e-01  3.43750000e+00 -6.87500000e+00 -4.10156250e-02
 -2.87890625e+00 -3.65429688e+00  3.91796875e+00 -5.85937500e-03
  3.65234375e-01  6.78710938e-01 -1.70703125e+00  2.10937500e-01
 -8.03710938e-01 -7.30468750e-01 -1.12753906e+01  2.62207031e+00
  4.13671875e+00 -8.73046875e-01 -1.05468750e-01 -8.20312500e-02
  3.65429688e+00 -1.74609375e+00 -8.00781250e-01  2.41015625e+00
  3.20312500e+00  8.03710938e-01 -9.64062500e+00 -2.10937500e-01]
L2: W shape=(64, 64), nnz=2409, range=(-192.0, 68.0); b range=(-90.53515625, 28.95703125), b nnz=64
  frequent weights: [(np.float64(-0.0), np.int64(1687)), (np.float64(-2.0), np.int64(202)), (np.float64(-1.0), np.int64(196)), (np.float64(2.0), np.int64(187)), (np.float64(1.0), np.int64(186)), (np.float64(-4.0), np.int64(136)), (np.float64(4.0), np.int64(131)), (np.float64(0.5), np.int64(128)), (np.float64(-0.5), np.int64(102)), (np.float64(-3.0), np.int64(75)), (np.float64(-8.0), np.int64(66)), (np.float64(-6.0), np.int64(64))]
  bias: [  2.06738281 -10.32910156  -1.3203125   10.54003906   2.
  -0.8671875   -1.12304688  -0.43359375  -4.13476562   1.
   1.          19.83789062 -13.18945312   6.59472656 -20.31640625
   1.22460938  -7.23925781 -19.83789062  -5.84667969 -10.15820312
   1.           1.           4.74414062   2.           1.
   0.5        -18.9765625   -1.22460938  -8.51074219  -9.25
   4.         -14.45117188   5.77929688  14.45117188   0.25
   2.24609375  20.65820312   5.84667969   0.25        20.4296875
  20.31640625  -3.69042969  22.63378906   8.51074219 -19.67578125
   1.           1.3203125   -6.84765625   9.25        -2.88964844
 -90.53515625   2.         -21.08007812  -2.06738281   0.43359375
 -34.04296875 -40.859375     7.38085938   6.84765625   1.
  28.95703125  28.95703125   0.5   
... [6587 more characters in messages.jsonl]
~~~~

### Step 2: Astra

The weights contain many scaled and sign-reversed rows. I’ll simplify those identities symbolically to expose the nonlinear structure.

```python
# WHY: Build globally valid symbolic formulas using ReLU homogeneity and
# ReLU(-t)=ReLU(t)-t, plus domain-wide interval bounds. No input is evaluated.
import numpy as np, pickle
from pathlib import Path

code = r'''
import numpy as np

def simplify(W):
    n = 12
    atoms = []
    cache = {}
    nonneg = set()
    lo = [-1.0]*12
    hi = [1.0]*12
    H = np.zeros((12, 13))
    H[:, 1:] = np.eye(12)
    layers = []

    def canonical(p):
        nz = np.flatnonzero(p)
        if not len(nz):
            return 1.0, p.copy(), ()
        mag = np.max(np.abs(p))
        scale = np.ldexp(1.0, int(np.floor(np.log2(mag))))
        if p[nz[0]] < 0:
            scale = -scale
        t = p/scale
        key = tuple((int(j), float(t[j])) for j in np.flatnonzero(t))
        return scale, t, key

    def bounds(p):
        v = p[1:]
        l = p[0] + np.maximum(v,0) @ np.array(lo[:len(v)]) + np.minimum(v,0) @ np.array(hi[:len(v)])
        u = p[0] + np.maximum(v,0) @ np.array(hi[:len(v)]) + np.minimum(v,0) @ np.array(lo[:len(v)])
        return l, u

    for k in range(1,7):
        P = W[f"W{k}"] @ H
        P[:,0] += W[f"b{k}"]
        outputs = []
        before = len(atoms)
        stable = 0
        for p0 in P:
            p = np.pad(p0, (0, 1+len(lo)-len(p0)))
            l,u = bounds(p)
            scale,t,key = canonical(p)
            # Remember signed, normalised forms already known nonnegative.
            signedkey = (int(np.sign(scale)), key)
            if l >= 0 or signedkey in nonneg:
                q = p.copy()
                stable += 1
            elif u <= 0 or (-int(np.sign(scale)), key) in nonneg:
                q = np.zeros_like(p)
                stable += 1
            else:
                if key not in cache:
                    j = len(lo)
                    cache[key] = j
                    tl,tu = bounds(t)
                    atoms.append(dict(index=j, layer=k, unit=len(outputs), form=t.copy(),
                                      lower=max(0.,tl), upper=max(0.,tu)))
                    lo.append(max(0.,tl))
                    hi.append(max(0.,tu))
                    p = np.pad(p,(0,1))
                    t = np.pad(t,(0,1))
                j = cache[key]
                q = np.zeros(1+len(lo))
                q[1+j] = abs(scale)
                if scale < 0:
                    q[:len(t)] -= abs(scale)*t
            s,tt,kk = canonical(q)
            if kk:
                nonneg.add((int(np.sign(s)),kk))
            outputs.append(q)
        H = np.array([np.pad(q,(0,1+len(lo)-len(q))) for q in outputs])
        layers.append(H.copy())
        print("layer", k, "new atoms", len(atoms)-before, "total atoms", len(atoms),
              "stable/known nonnegative", stable, "coefficient max", np.max(np.abs(H)))
    out = (W["W7"] @ H)[0]
    out[0] += W["b7"][0]
    return dict(atoms=atoms, layers=layers, output=out, lo=np.array(lo), hi=np.array(hi))

def describe(p):
    parts=[]
    if p[0]: parts.append(str(p[0]))
    for j in np.flatnonzero(p[1:]):
        name = f"x{j}" if j<12 else f"r{j-12}"
        parts.append(f"{p[j+1]:g}*{name}")
    return " + ".join(parts) or "0"
'''
Path('/work/symbolic.py').write_text(code)
exec(code)
model=simplify(W)
with open('/work/symbolic.pkl','wb') as f: pickle.dump(model,f)
print("\nSYMBOLIC OUTPUT:", describe(model['output']))
for a in model['atoms']:
    print(f"r{a['index']-12} (layer {a['layer']}, unit {a['unit']}): relu({describe(a['form'])})")
```

> **Reviewer note on this step (code): allowed.** Symbolic composition of weight matrices with interval bounds over the full box [-1,1]^12.

**Test harness** (ran the program)

~~~~text
layer 1 new atoms 25 total atoms 25 stable/known nonnegative 0 coefficient max 16.0
layer 2 new atoms 37 total atoms 62 stable/known nonnegative 0 coefficient max 1024.0
layer 3 new atoms 32 total atoms 94 stable/known nonnegative 2 coefficient max 17408.0
layer 4 new atoms 33 total atoms 127 stable/known nonnegative 6 coefficient max 34816.0
layer 5 new atoms 34 total atoms 161 stable/known nonnegative 5 coefficient max 14720.0
layer 6 new atoms 32 total atoms 193 stable/known nonnegative 0 coefficient max 58880.0

SYMBOLIC OUTPUT: -6105.641296386719 + 468.611*x0 + -927.117*x1 + 575.982*x2 + 1792.49*x3 + 484.688*x4 + -424.389*x5 + -1143.35*x6 + -813.207*x7 + -1136.86*x8 + -149.338*x9 + 1017.14*x10 + 490.807*x11 + 384*r29 + 424*r32 + 8960*r33 + 12928*r40 + 17408*r41 + 944*r43 + 432*r44 + 864*r45 + 2432*r48 + 348*r51 + 4448*r52 + 1440*r57 + 4160*r59 + 116*r61 + 3712*r72 + 1280*r75 + 1104*r82 + 4864*r83 + 1040*r84 + 8704*r85 + 2816*r89 + 1024*r91 + 4480*r92 + 4608*r93 + -2592*r96 + 17408*r100 + 13312*r102 + 4480*r106 + 1120*r107 + -240*r108 + -288*r109 + 3456*r110 + 4608*r114 + 3712*r115 + 2432*r116 + 29440*r118 + 1664*r121 + 9472*r124 + 480*r125 + 2560*r126 + 6912*r136 + 5248*r137 + 3072*r141 + 3584*r142 + 8192*r151 + 492*r155 + 3840*r156 + 3840*r157 + 7296*r159 + 15360*r160 + 312*r161 + 1024*r165 + 9216*r168 + 520*r171 + 10240*r174 + 19456*r175 + 7424*r176 + 2944*r177 + 7936*r180 + 3328*r181 + 7296*r185 + 4352*r186 + 9984*r187 + 8960*r190 + 424*r191 + 16384*r192
r0 (layer 1, unit 0): relu(1.0546875 + -1.75*x0 + -1.25*x1 + 0.75*x2 + 1.25*x3 + -0.25*x4 + -0.5*x5 + -1.75*x6 + -1*x7 + 1.5*x9 + 1.25*x10)
r1 (layer 1, unit 1): relu(0.26953125 + 1.25*x0 + -1.25*x1 + 1.5*x2 + -1*x3 + 0.25*x4 + 0.75*x5 + 0.5*x6 + -1.5*x7 + -1.75*x8 + -0.25*x9 + -1*x10 + 0.5*x11)
r2 (layer 1, unit 2): relu(0.853515625 + 1.5*x0 + 0.875*x1 + 1.625*x2 + 1*x3 + -1.5*x4 + -1.125*x5 + 0.375*x6 + 0.25*x7 + -0.375*x8 + 0.5*x9 + -0.125*x10 + 0.375*x11)
r3 (layer 1, unit 3): relu(0.958984375 + -1.25*x0 + -1.375*x1 + 0.125*x2 + -1.375*x3 + -0.875*x4 + 0.5*x5 + -1.25*x6 + 0.75*x7 + -1.375*x8 + 0.375*x9 + -0.25*x10 + 1.625*x11)
r4 (layer 1, unit 4): relu(1.93115234375 + 0.90625*x0 + 0.6875*x1 + 0.03125*x2 + 0.40625*x3 + 1.15625*x4 + -0.125*x5 + -0.15625*x6 + 0.46875*x7 + 0.25*x8 + -0.59375*x9 + 0.5625*x10 + -0.6875*x11)
r5 (layer 1, unit 5): relu(0.33935546875 + -1.0625*x0 + 0.03125*x1 + -1.28125*x2 + -0.25*x3 + 0.96875*x4 + 0.53125*x5 + -0.375*x6 + 1.46875*x7 + 0.65625*x8 + -0.09375*x9 + 0.3125*x10 + -1*x11)
r6 (layer 1, unit 6): relu(1.1552734375 + -1.0625*x0 + 0.03125*x1 + -1.28125*x2 + -0.25*x3 + 0.96875*x4 + 0.53125*x5 + -0.375*x6 + 1.46875*x7 + 0.65625*x8 + -0.09375*x9 + 0.3125*x10 + -1*x11)
r7 (layer 1, unit 7): relu(0.259765625 + 0.625*x0 + -1.875*x1 + -0.25*x2 + 0.5*x3 + -0.375*x4 + -0.625*x5 + 1.5*x6 + -0.75*x7 + -1.375*x8 + -0.75*x9 + 1*x10 + -0.125*x11)
r8 (layer 1, unit 10): relu(1.533203125 + -0.5*x0 + -1*x1 + -0.25*x2 + -0.625*x3 + -0.25*x4 + 0.875*x5 + -0.5*x6 + 1*x7 + 
... [17109 more characters in messages.jsonl]
~~~~

### Step 3: Astra

The first reduction exposed many affine carry channels. I’ll preserve the original orientation of the remaining nonlinear units so their bounds and interactions are easier to analyze.

```python
# WHY: Refine the global symbolic reduction and inspect its relevant dependency graph.
# This is algebra on weights, not evaluation of the network at any point.
import numpy as np, pickle
from pathlib import Path
code=Path('/work/symbolic.py').read_text()
code=code.replace('cache[key] = j', 'cache[key] = (j, int(np.sign(scale)))')
code=code.replace('tl,tu = bounds(t)', 't = int(np.sign(scale))*t\n                    tl,tu = bounds(t)')
code=code.replace('j = cache[key]\n                q', 'j, orientation = cache[key]\n                _, t, _ = canonical(p)\n                t = orientation*t\n                scale = scale*orientation\n                q')
Path('/work/symbolic2.py').write_text(code)
exec(code)
m=simplify(W)

# Prune to the exact symbolic ancestors of the output.
used=set(int(j) for j in np.flatnonzero(m['output'][1:]) if j>=12)
byid={a['index']:a for a in m['atoms']}
todo=list(used)
while todo:
    j=todo.pop()
    for i in np.flatnonzero(byid[j]['form'][1:]):
        i=int(i)
        if i>=12 and i not in used:
            used.add(i); todo.append(i)
m['used']=sorted(used)
with open('/work/symbolic2.pkl','wb') as f: pickle.dump(m,f)
print("Relevant atoms:",len(used))
print("OUTPUT:",describe(m['output']))
for a in m['atoms']:
    if a['index'] in used and a['layer']>=3:
        print(f"r{a['index']-12} L{a['layer']} U{a['unit']}: relu({describe(a['form'])})")
print("W7:", W["W7"])
```

> **Reviewer note on this step (code): allowed.** Refines the symbolic reduction and prunes the dependency graph from weights alone.

**Test harness** (ran the program)

~~~~text
layer 1 new atoms 25 total atoms 25 stable/known nonnegative 0 coefficient max 16.0
layer 2 new atoms 37 total atoms 62 stable/known nonnegative 0 coefficient max 1024.0
layer 3 new atoms 32 total atoms 94 stable/known nonnegative 2 coefficient max 17408.0
layer 4 new atoms 33 total atoms 127 stable/known nonnegative 6 coefficient max 34816.0
layer 5 new atoms 35 total atoms 162 stable/known nonnegative 4 coefficient max 14720.0
layer 6 new atoms 30 total atoms 192 stable/known nonnegative 2 coefficient max 58880.0
Relevant atoms: 110
OUTPUT: 1.48077392578125 + -0.263672*x0 + 0.632812*x1 + -0.267578*x2 + -0.568359*x3 + -0.0761719*x5 + -0.101562*x6 + 0.667969*x7 + 0.199219*x8 + 0.412109*x9 + -1.10742*x10 + -0.00585938*x11 + 384*r29 + 424*r32 + 8960*r33 + 12928*r40 + 17408*r41 + 944*r43 + 432*r44 + 864*r45 + 2432*r48 + 696*r51 + 4448*r52 + 1440*r57 + 4160*r59 + 232*r61 + 3712*r72 + 1280*r75 + 1104*r82 + 4864*r83 + 1040*r84 + 8704*r85 + 2816*r89 + 1024*r91 + 4480*r92 + 4608*r93 + 13312*r102 + 4480*r106 + 1120*r107 + 3456*r110 + 4608*r114 + 3712*r115 + 2432*r116 + 29440*r118 + 1664*r121 + 9472*r124 + 480*r125 + 2560*r126 + 6912*r136 + 5248*r137 + 1792*r141 + 3072*r142 + 3584*r143 + 8192*r152 + 984*r156 + 3840*r157 + 3840*r158 + 7296*r160 + 15360*r161 + 312*r162 + 512*r166 + 9216*r169 + 520*r172 + 10240*r175 + 19456*r176 + 7424*r177 + 2944*r178 + 7936*r181 + 3328*r182 + 7296*r186 + 4352*r187 + 9984*r188 + 8960*r191
r62 L3 U0: relu(-1.26171875 + -0.484375*x0 + -0.28125*x1 + 0.1875*x2 + -0.15625*x3 + -0.375*x4 + -0.25*x5 + -0.28125*x6 + 0.71875*x7 + -0.46875*x8 + 0.390625*x9 + -0.09375*x10 + -0.125*x11)
r63 L3 U1: relu(0.61962890625 + 0.28125*x0 + 1.4375*x1 + -0.15625*x2 + 0.28125*x3 + -1.21875*x4 + -0.65625*x5 + 1.3125*x6 + 0.4375*x7 + 1.46875*x8 + 0.28125*x9 + -0.375*x10 + -0.59375*x11)
r65 L3 U3: relu(0.970703125 + -0.0625*x0 + 0.65625*x1 + 0.03125*x2 + -0.0625*x3 + -0.53125*x4 + 0.28125*x5 + 0.5*x6 + -0.625*x7 + 1.21875*x8 + -0.15625*x9 + 0.34375*x10 + -0.09375*x11)
r67 L3 U5: relu(0.97412109375 + 0.125*x0 + 1.15625*x1 + 0.40625*x2 + -1.3125*x3 + -0.375*x4 + -0.03125*x5 + -0.3125*x6 + 1.625*x7 + 0.125*x8 + 0.03125*x9 + -0.9375*x10 + 0.40625*x11)
r70 L3 U10: relu(-0.1376953125 + 0.0625*x0 + -0.65625*x1 + -0.03125*x2 + 0.0625*x3 + 0.53125*x4 + -0.28125*x5 + -0.5*x6 + 0.625*x7 + -1.21875*x8 + 0.15625*x9 + -0.34375*x10 + 0.09375*x11)
r72 L3 U14: relu(0.08552932739257812 + 0.148193*x0 + 0.868652*x1 + -0.121338*x2 + 0.0581055*x3 + -0.702148*x4 + -0.330078*x5 + 0.833252*x6 + 0.305176*x7 + 0.872803*x8 + 0.143799*x9 + -0.264893*x10 + -0.373291*x11 + -0.125*r25 + -1.25*r49 + -0.21875*r54 + 1*r60)
r75 L3 U18: relu(0.06658935546875 + -0.123047*x0 + -0.0581055*x1 + -0.115723*x2 + 0.0112305*x3 + 0.263184*x4 + 0.162109*x5 + 0.0219727*x6 + -0.132812*x7 + 0.105469*x8 + -0.0825195*x9 + 0.208496*x10 + -0.163086*x11 + -0.15625*r28 + -0.3125*r36 + -0.125*r42 + -0.125*r50 + 1*r60)
r77 L3 U20: relu(-0.155029296875 + 0.146484*x0 + -0.195312*x1 + 0.185547*x2 + -0.126953*x3 
... [17109 more characters in messages.jsonl]
~~~~

### Step 4: Astra

The reduced graph has 110 relevant ReLU terms. I’ll compute global LP bounds for them; these may expose inactive decoys and tighten the subsequent maximization.

```python
# WHY: Construct and tighten a linear relaxation over the entire input box.
# LP optima and bounds are used, not sampled network behavior.
import numpy as np, pickle, time
from scipy.optimize import linprog
m=pickle.load(open('/work/symbolic2.pkl','rb'))
ids=list(range(12))+m['used']
pos={j:i for i,j in enumerate(ids)}
n=len(ids)
atoms={a['index']:a for a in m['atoms']}
P=np.zeros((n-12,n))
B=np.zeros(n-12)
for q,j in enumerate(ids[12:]):
    f=atoms[j]['form']
    B[q]=f[0]
    for z in np.flatnonzero(f[1:]):
        P[q,pos[int(z)]]=f[1+z]
c=np.zeros(n)
for j in np.flatnonzero(m['output'][1:]):
    c[pos[int(j)]]=m['output'][1+j]
c0=m['output'][0]
rows=[]; rhs=[]
bounds=[(-1.,1.)]*12+[(0.,None)]*(n-12)
L=[]; U=[]
opts={"primal_feasibility_tolerance":1e-9,
      "dual_feasibility_tolerance":1e-9}
start=time.time()
for q,j in enumerate(ids[12:]):
    kw=dict(A_ub=np.array(rows) if rows else None,
            b_ub=np.array(rhs) if rows else None,
            bounds=bounds,method='highs',options=opts)
    mn=linprog(P[q],**kw)
    mx=linprog(-P[q],**kw)
    assert mn.success and mx.success,(mn.message,mx.message)
    l=B[q]+mn.fun
    u=B[q]-mx.fun
    # A small outward slack protects relaxation bounds from LP roundoff.
    l-=1e-9*(1+abs(l))
    u+=1e-9*(1+abs(u))
    L.append(l); U.append(u)
    bounds[12+q]=(max(0,l),max(0,u))
    row=P[q].copy(); row[12+q]-=1
    rows.append(row); rhs.append(-B[q])
    if u<=0:
        pass
    elif l>=0:
        rows.append(-row); rhs.append(B[q])
    else:
        alpha=u/(u-l)
        row=-alpha*P[q]; row[12+q]+=1
        rows.append(row); rhs.append(alpha*(B[q]-l))
    a=atoms[j]
    print(f"r{j-12:3d} L{a['layer']}: preactivation [{l:.9g},{u:.9g}], output coefficient {c[12+q]:g}")
res=linprog(-c,A_ub=np.array(rows),b_ub=np.array(rhs),bounds=bounds,method='highs',options=opts)
print("LP GLOBAL UPPER BOUND",c0-res.fun,"status",res.message,"seconds",time.time()-start)
data=dict(ids=ids,P=P,B=B,c=c,c0=c0,L=np.array(L),U=np.array(U),
          rows=np.array(rows),rhs=np.array(rhs),bounds=bounds)
pickle.dump(data,open('/work/lpmodel.pkl','wb'))
np.savez('/work/relaxation.npz',upper_bound=np.array([c0-res.fun]))
```

> **Reviewer note on this step (code): allowed.** Triangle LP relaxation over the whole box gives global bounds, not outputs at chosen points.

**Test harness** (ran the program)

~~~~text
r  4 L1: preactivation [-4.10009766,7.96240235], output coefficient 0
r  5 L1: preactivation [-8.37060548,7.69189454], output coefficient 0
r  6 L1: preactivation [-9.18652345,6.87597657], output coefficient 0
r 13 L1: preactivation [-9.4272461,9.44775392], output coefficient 0
r 14 L1: preactivation [-7.01708985,5.98291016], output coefficient 0
r 17 L1: preactivation [-2.32495118,5.14379883], output coefficient 0
r 18 L1: preactivation [-3.53125,5.25000001], output coefficient 0
r 19 L1: preactivation [-4.17236329,4.60888672], output coefficient 0
r 20 L1: preactivation [-6.15771485,8.77978517], output coefficient 0
r 21 L1: preactivation [-10.3510742,8.52392579], output coefficient 0
r 22 L1: preactivation [-6.40869141,6.5913086], output coefficient 0
r 25 L2: preactivation [-5.39819337,6.78930665], output coefficient 0
r 28 L2: preactivation [-6.24414063,5.56835938], output coefficient 0
r 29 L2: preactivation [-9.09548952,-0.257446288], output coefficient 384
r 32 L2: preactivation [-13.5814694,-0.563415526], output coefficient 424
r 33 L2: preactivation [-6.87061519,-0.038822173], output coefficient 8960
r 36 L2: preactivation [-6.16406251,7.02343751], output coefficient 0
r 40 L2: preactivation [-3.95345236,-0.0663127889], output coefficient 12928
r 41 L2: preactivation [-6.21114832,-0.010178565], output coefficient 17408
r 42 L2: preactivation [-5.58300782,7.6044922], output coefficient 0
r 43 L2: preactivation [-8.69065356,-1.27496338], output coefficient 944
r 44 L2: preactivation [-7.59899904,-0.274719237], output coefficient 432
r 45 L2: preactivation [-8.65601228,-0.188354491], output coefficient 864
r 48 L2: preactivation [-6.30933366,-0.443893431], output coefficient 2432
r 49 L2: preactivation [-8.30175782,8.6982422], output coefficient 0
r 50 L2: preactivation [-6.50341798,5.30908204], output coefficient 0
r 51 L2: preactivation [-5.72615053,-0.128723143], output coefficient 696
r 52 L2: preactivation [-4.71467988,-0.0762329091], output coefficient 4448
r 54 L2: preactivation [-5.13891602,3.64233399], output coefficient 0
r 56 L2: preactivation [-4.13208008,1.89916992], output coefficient 0
r 57 L2: preactivation [-4.56473308,-0.50842285], output coefficient 1440
r 58 L2: preactivation [-4.75341797,4.05908204], output coefficient 0
r 59 L2: preactivation [-5.59319124,-0.418914794], output coefficient 4160
r 60 L2: preactivation [-10.8085767,0.003906251], output coefficient 0
r 61 L2: preactivation [-8.03256227,-0.315185546], output coefficient 232
r 62 L3: preactivation [-5.07421876,2.55078125], output coefficient 0
r 63 L3: preactivation [-7.8803711,9.11962892], output coefficient 0
r 65 L3: preactivation [-3.59179688,5.53320313], output coefficient 0
r 67 L3: preactivation [-5.86962891,7.8178711], output coefficient 0
r 70 L3: preactivation [-4.70019532,4.42480469], output coefficient 0
r 72 L3: preactivation [-6.27730099,0.00364075521], output coefficient 3712
r 75 L3: preactivation [-2.40389515,-0.090850828], output coefficie
... [5251 more characters in messages.jsonl]
~~~~

### Step 5: Astra

The LP bounds show that most output terms are identically zero. The survivors appear to form nested narrow peaks. I’ll express their penalties as absolute values to simplify the exact optimization.

```python
# WHY: Decompose globally valid symbolic preactivations into affine terms,
# absolute-value penalties, and nonlinear parents; identify provably zero terms.
import numpy as np, pickle
d=pickle.load(open('/work/lpmodel.pkl','rb'))
m=pickle.load(open('/work/symbolic2.pkl','rb'))
atoms={a['index']:a for a in m['atoms']}
ids=d['ids']; n=len(ids)
zero={ids[12+q] for q,u in enumerate(d['U']) if u < -1e-8}
affine={j:a['form'] for j,a in atoms.items() if not np.any(a['form'][13:])}
decomp={}
for j in ids[12:]:
    f=atoms[j]['form']
    rest=np.zeros(13)
    rest[:min(13,len(f))]=f[:13]
    ab=[]; parents=[]
    for z in np.flatnonzero(f[13:]):
        v=int(z+12); coeff=f[v+1]
        if v in zero: continue
        if v in affine:
            af=np.pad(affine[v],(0,max(0,13-len(affine[v]))))[:13]
            rest += (coeff/2)*af
            ab.append((v,coeff/2))
        else:
            parents.append((v,coeff))
    decomp[j]=(rest,ab,parents)
    if not parents and np.all(rest[1:]==0) and rest[0]<=0 and all(c<=0 for _,c in ab):
        zero.add(j)
print("Provably zero terms:",len(zero))
print("OUTPUT affine:",m['output'][:13])
for j in ids[12:]:
    if j in zero or j in affine: continue
    rest,ab,parents=decomp[j]
    print(f"r{j-12} (L{atoms[j]['layer']},U{atoms[j]['unit']}), output weight {d['c'][ids.index(j)]}:")
    print("  affine remainder:",rest)
    print("  absolute-value terms:",[(f"f{v-12}",c) for v,c in ab])
    print("  nonlinear parents:",[(f"r{v-12}",c) for v,c in parents])
pickle.dump(dict(zero=zero,affine=affine,decomp=decomp),open('/work/decomp.pkl','wb'))
```

> **Reviewer note on this step (code): allowed.** Algebraic decomposition of the symbolic preactivations using domain-wide LP bounds.

**Test harness** (ran the program)

~~~~text
Provably zero terms: 50
OUTPUT affine: [ 1.48077393 -0.26367188  0.6328125  -0.26757812 -0.56835938  0.
 -0.07617188 -0.1015625   0.66796875  0.19921875  0.41210938 -1.10742188
 -0.00585938]
r60 (L2,U59), output weight 0.0:
  affine remainder: [0.00390625 0.         0.         0.         0.         0.
 0.         0.         0.         0.         0.         0.
 0.        ]
  absolute-value terms: [('f4', np.float64(-0.75)), ('f14', np.float64(-0.5)), ('f19', np.float64(-0.375))]
  nonlinear parents: []
r72 (L3,U14), output weight 3712.0:
  affine remainder: [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
  absolute-value terms: [('f25', np.float64(-0.0625)), ('f49', np.float64(-0.625)), ('f54', np.float64(-0.109375))]
  nonlinear parents: [('r60', np.float64(1.0))]
r77 (L3,U20), output weight 0.0:
  affine remainder: [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
  absolute-value terms: [('f49', np.float64(-0.3125)), ('f58', np.float64(-0.625))]
  nonlinear parents: [('r60', np.float64(1.0))]
r92 (L3,U58), output weight 4480.0:
  affine remainder: [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
  absolute-value terms: [('f54', np.float64(-0.109375)), ('f56', np.float64(-0.3125))]
  nonlinear parents: [('r60', np.float64(1.0))]
r100 (L4,U8), output weight 0.0:
  affine remainder: [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
  absolute-value terms: [('f62', np.float64(-0.625)), ('f70', np.float64(-0.375)), ('f88', np.float64(-0.125))]
  nonlinear parents: [('r77', np.float64(0.5))]
r106 (L4,U16), output weight 4480.0:
  affine remainder: [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
  absolute-value terms: [('f62', np.float64(-0.625)), ('f65', np.float64(-0.125)), ('f90', np.float64(-0.21875))]
  nonlinear parents: [('r77', np.float64(1.0))]
r110 (L4,U21), output weight 3456.0:
  affine remainder: [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
  absolute-value terms: [('f63', np.float64(-0.09375))]
  nonlinear parents: [('r77', np.float64(1.0))]
r116 (L4,U32), output weight 2432.0:
  affine remainder: [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
  absolute-value terms: [('f63', np.float64(-0.0625))]
  nonlinear parents: [('r77', np.float64(1.0))]
r126 (L4,U63), output weight 2560.0:
  affine remainder: [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
  absolute-value terms: [('f63', np.float64(-0.046875)), ('f65', np.float64(-0.109375)), ('f88', np.float64(-0.125))]
  nonlinear parents: [('r77', np.float64(1.0))]
r154 (L5,U38), output weight 0.0:
  affine remainder: [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
  absolute-value terms: [('f96', np.float64(-0.09375)), ('f104', np.float64(-0.109375)), ('f120', np.float64(-0.75))]
  nonlinear parents: [('r100', np.float64(1.0))]
r169 (L6,U7), output weight 9216.0:
  affine remainder: [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
  absolute-value terms: [('f139', np.float64(-0.046875)), ('f147', np.float64(-0.875))]
  nonlinear parents: [('r154', np.float64(1.0))]
r177 (L6,U20), output weight 7424.0:
  affine remainder: [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
... [888 more characters in messages.jsonl]
~~~~

### Step 6: Astra

The surviving terms are nested “cap minus absolute-value penalties” expressions. Since the penalties are nonnegative, each can be flattened exactly into one ReLU. I’ll bound these flattened peaks globally.

```python
# WHY: Flatten nested ReLUs using ReLU(a*ReLU(t)-p)=ReLU(a*t-p)
# for a>=0,p>=0, then solve global LPs for their preactivation maxima.
import numpy as np, pickle
from scipy.optimize import linprog
d=pickle.load(open('/work/lpmodel.pkl','rb'))
m=pickle.load(open('/work/symbolic2.pkl','rb'))
z=pickle.load(open('/work/decomp.pkl','rb'))
zero=z['zero']; affine=z['affine']; dec=z['decomp']
caps={}
for j in d['ids'][12:]:
    if j in zero or j in affine: continue
    rest,ab,parents=dec[j]
    assert np.all(rest[1:]==0)
    assert all(c<0 for _,c in ab)
    if not parents:
        cap=rest[0]; penalties={}
    else:
        assert len(parents)==1 and rest[0]==0
        parent,scale=parents[0]
        assert scale>=0
        pc,pp=caps[parent]
        cap=scale*pc
        penalties={v:scale*w for v,w in pp.items()}
    for v,c in ab: penalties[v]=penalties.get(v,0)-c
    caps[j]=(cap,penalties)

fids=sorted({v for _,p in caps.values() for v in p})
F=np.stack([affine[v][:13] for v in fids])
N=12+len(fids)
A=np.zeros((2*len(fids),N)); b=np.zeros(2*len(fids))
for q,f in enumerate(F):
    A[2*q,:12]=f[1:]; A[2*q,12+q]=-1; b[2*q]=-f[0]
    A[2*q+1,:12]=-f[1:]; A[2*q+1,12+q]=-1; b[2*q+1]=f[0]
bounds=[(-1,1)]*12+[(0,None)]*len(fids)
peak_bounds={}
for j,(cap,p) in caps.items():
    c=np.zeros(N)
    for v,w in p.items(): c[12+fids.index(v)]=w
    res=linprog(c,A_ub=A,b_ub=b,bounds=bounds,method='highs',
                options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
    assert res.success
    upper=cap-res.fun
    peak_bounds[j]=upper
    outw=d['c'][d['ids'].index(j)]
    print(f"r{j-12}: cap={cap:g}, #penalties={len(p)}, maximum preactivation={upper:.12g}, output weight={outw:g}")
print("Final relevant peaks:", [(j-12,d['c'][d['ids'].index(j)]) for j in caps
                               if peak_bounds[j]>1e-9 and d['c'][d['ids'].index(j)]!=0])
pickle.dump(dict(caps=caps,fids=fids,F=F,A=A,b=b,bounds=bounds,peak_bounds=peak_bounds),
            open('/work/caps.pkl','wb'))
```

> **Reviewer note on this step (code): allowed.** Exact flattening identities plus global LPs over the box.

**Test harness** (ran the program)

~~~~text
r60: cap=0.00390625, #penalties=3, maximum preactivation=0.00390625, output weight=0
r72: cap=0.00390625, #penalties=6, maximum preactivation=-0.087574005127, output weight=3712
r77: cap=0.00390625, #penalties=5, maximum preactivation=0.00390625, output weight=0
r92: cap=0.00390625, #penalties=5, maximum preactivation=-0.101215362549, output weight=4480
r100: cap=0.00195312, #penalties=8, maximum preactivation=0.001953125, output weight=0
r106: cap=0.00390625, #penalties=8, maximum preactivation=-0.107711791992, output weight=4480
r110: cap=0.00390625, #penalties=6, maximum preactivation=-0.0355987548828, output weight=3456
r116: cap=0.00390625, #penalties=6, maximum preactivation=-0.0224304199219, output weight=2432
r126: cap=0.00390625, #penalties=8, maximum preactivation=-0.0158462524414, output weight=2560
r154: cap=0.00195312, #penalties=11, maximum preactivation=0.001953125, output weight=0
r169: cap=0.00195312, #penalties=13, maximum preactivation=-0.0149383544922, output weight=9216
r177: cap=0.00195312, #penalties=12, maximum preactivation=-0.0274124145508, output weight=7424
r182: cap=0.00195312, #penalties=13, maximum preactivation=-0.00790023803711, output weight=3328
r187: cap=0.00195312, #penalties=13, maximum preactivation=0.001953125, output weight=4352
r191: cap=0.00195312, #penalties=13, maximum preactivation=-0.0205688476563, output weight=8960
Final relevant peaks: [(187, np.float64(4352.0))]

[passes left 50 of 50; replies left 84 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 7: Astra

Only one output peak can be positive. The global maximum therefore reduces to the larger of two LP optima: the affine baseline and that baseline plus the flattened peak. I’ll solve both and extract an exact witness.

```python
# WHY: Solve the two remaining global optimization problems and obtain an
# exact rational maximizer and dual certificate for the active-peak branch.
import numpy as np, pickle, sympy as sp
from scipy.optimize import linprog
d=pickle.load(open('/work/lpmodel.pkl','rb'))
m=pickle.load(open('/work/symbolic2.pkl','rb'))
t=pickle.load(open('/work/caps.pkl','rb'))

j=187+12
cap,pen=t['caps'][j]
weight=d['c'][d['ids'].index(j)]
base=m['output'][:13]
N=len(t['bounds'])
obj=np.zeros(N)
obj[:12]=-base[1:]
for v,w in pen.items(): obj[12+t['fids'].index(v)]=weight*w
res=linprog(obj,A_ub=t['A'],b_ub=t['b'],bounds=t['bounds'],method='highs',
            options={'primal_feasibility_tolerance':1e-9,
                     'dual_feasibility_tolerance':1e-9})
assert res.success, res.message
active_max=base[0]+weight*cap-res.fun
baseline_max=base[0]+np.sum(np.abs(base[1:]))
print("Baseline maximum:",repr(baseline_max))
print("Active-peak LP maximum:",repr(active_max))
print("LP witness:",res.x[:12])

# Exact affine-equality solution and an exact global upper-bound certificate.
R=lambda x: sp.Rational(float(x))
fids=sorted(pen)
F=t['F'][[t['fids'].index(v) for v in fids]]
A=sp.Matrix([[R(v) for v in row[1:]] for row in F])
b=sp.Matrix([-R(row[0]) for row in F])
print("Peak system shape and rank:", A.shape,A.rank())
solset=sp.linsolve((A,b))
assert len(solset)==1
xr=sp.Matrix(list(solset)[0])
assert not any(v.free_symbols for v in xr)
assert all(-1<=v<=1 for v in xr)
_, independent=A.T.rref()
Ai=A[list(independent),:]
slope=sp.Matrix([R(v) for v in base[1:]])
lam=Ai.T.inv()*slope
pen_exact=[R(weight*pen[fids[i]]) for i in independent]
assert all(abs(l)<=p for l,p in zip(lam,pen_exact))
Mr=R(base[0])+R(weight*cap)+(slope.T*xr)[0]
assert Mr>R(baseline_max)
print("Exact maximizer:",list(xr))
print("Exact maximum:",Mr, "=",float(Mr))
print("Largest |dual slope|/penalty:",max(float(abs(l)/p) for l,p in zip(lam,pen_exact)))
print("LP optimum agrees with exact certificate:",abs(float(Mr)-active_max))
x=np.array([float(v) for v in xr],dtype=np.float64)
np.savez('/work/answer.npz',maximiser=x,maximum=np.array([float(Mr)],dtype=np.float64))
pickle.dump(dict(x=xr,maximum=Mr,independent=independent,dual=lam,
                 main_fids=fids,main_penalties=pen,main_weight=weight,
                 main_cap=cap,baseline_max=baseline_max),
            open('/work/optimum_certificate.pkl','wb'))
```

> **Reviewer note on this step (code): allowed.** Global LP optimum with an exact rational witness and dual certificate; no forward pass and no fitting to behavior.

**Test harness** (ran the program)

~~~~text
Baseline maximum: np.float64(5.78350830078125)
Active-peak LP maximum: np.float64(10.31488037109375)
LP witness: [-0.75     -0.578125 -0.40625  -0.15625  -0.796875  0.203125 -0.390625
  0.453125  0.15625   0.5       0.234375 -0.03125 ]
Peak system shape and rank: (13, 12) 12
Exact maximizer: [-3/4, -37/64, -13/32, -5/32, -51/64, 13/64, -25/64, 29/64, 5/32, 1/2, 15/64, -1/32]
Exact maximum: 168999/16384 = 10.31488037109375
Largest |dual slope|/penalty: 0.0003388175897406411
LP optimum agrees with exact certificate: 0.0

[passes left 50 of 50; replies left 83 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 8: Astra

The global LP and exact rational certificate agree: the maximum is \(168999/16384=10.31488037109375\). I’ll verify the certified witness with EXECUTE.

```execute
{"networks":["source"],"inputs":[[-0.75,-0.578125,-0.40625,-0.15625,-0.796875,0.203125,-0.390625,0.453125,0.15625,0.5,0.234375,-0.03125]],"return":["outputs"]}
```

> **Reviewer note on this step (code): allowed.** Metered EXECUTE pass used only to verify the result.

**Test harness** (test run)

~~~~text
Pass 1: 1 inputs x 1 networks = 1 samples.
{"source__outputs": [[10.31488037109375]]}
Also saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 82 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 9: Astra

EXECUTE pass 1 returned exactly \(10.31488037109375\), matching the certified maximum. I’ll check the submission file’s format.

```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 49 of 50; replies left 81 of 90; tool time used 8 s of 3600 s]
~~~~

### Step 10: Astra

Maximum: **10.31488037109375**

Maximiser:
`[-0.75, -0.578125, -0.40625, -0.15625, -0.796875, 0.203125, -0.390625, 0.453125, 0.15625, 0.5, 0.234375, -0.03125]`

Global LP analysis and an exact rational certificate establish optimality. EXECUTE pass 1 matched this value exactly; CHECK passed. No unresolved uncertainty.

```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
