# Conversation: Prove two networks agree or show a difference (idle units added, first checker), case 04

| | |
|---|---|
| Task | [Prove two networks agree or show a difference](../../../README.md) |
| Result | **Passed** |
| How it counts | not scored, this version is not in the benchmark: older version, replaced by a corrected one |
| Rule check | followed the rules |
| Replies from Astra | 34 |
| Test runs used | 15 of 50 |
| Thinking time | 24 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver built symbolic affine expressions layer by layer. Interval bounds classified each unit as dead, always-active or ReLU, and ReLU units were grouped by matching normalized expressions. This showed that B's unmatched layer-2 groups equal A's with small nonnegative shifts (max 0.0088), while layers 3 and output align exactly after relabeling. It then took the region where all 110 changed layer-2 gates are active together, LP-maximized/minimized the directions of the first 128 layer-1 weight rows over that region, and screened these fixed witnesses with EXECUTE; the 5th point of batch 1 gave |Δ|≈1.618 (pass 14, reconfirmed pass 15) and was submitted with verdict 0.

**Rule check (followed the rules):** All code is symbolic analysis of the weights (LP/MILP/interval bounds over weight-defined regions) plus batching of fixed witness pools; network outputs came only from EXECUTE. The counterexample was picked from candidates already built, using EXECUTE results.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll first inspect the weights, then build affine expressions and interval bounds over the box. This does not evaluate either network at an input.

```python
# WHY: Inspect the supplied weight arrays and their structure without evaluating a network.
import numpy as np
print("W type:", type(W))
print("keys:", list(W.keys()))
for n in ("A", "B"):
    for l in range(1, 5):
        w, b = W[f"{n}_W{l}"], W[f"{n}_b{l}"]
        print(n, l, "shape", w.shape, "nonzero", np.count_nonzero(w),
              "weight range", (w.min(), w.max()), "bias range", (b.min(), b.max()))
np.savez("/work/weights.npz", **{k: np.asarray(v) for k, v in W.items()})
```


The inspection block above only reads the weights; it does not evaluate either network.

> **Reviewer note on this step (code): allowed.** Reads weight shapes and ranges only.

**Test harness** (ran the program)

~~~~text
W type: <class 'dict'>
keys: ['A_W1', 'A_b1', 'A_W2', 'A_b2', 'A_W3', 'A_b3', 'A_W4', 'A_b4', 'B_W1', 'B_b1', 'B_W2', 'B_b2', 'B_W3', 'B_b3', 'B_W4', 'B_b4']
A 1 shape (256, 16) nonzero 3822 weight range (np.float64(-8.0), np.float64(8.0)) bias range (np.float64(-87.0), np.float64(82.0))
A 2 shape (256, 256) nonzero 55120 weight range (np.float64(-94.5), np.float64(64.0)) bias range (np.float64(-82.09375), np.float64(379.5))
A 3 shape (256, 256) nonzero 51949 weight range (np.float64(-64.0), np.float64(36.0)) bias range (np.float64(-678.6875), np.float64(1744.0625))
A 4 shape (1, 256) nonzero 231 weight range (np.float64(-57.0), np.float64(49.875)) bias range (np.float64(-2005.5703125), np.float64(-2005.5703125))
B 1 shape (256, 16) nonzero 3814 weight range (np.float64(-8.0), np.float64(8.0)) bias range (np.float64(-12.0), np.float64(25.0))
B 2 shape (256, 256) nonzero 55352 weight range (np.float64(-94.5), np.float64(42.0)) bias range (np.float64(-236.3125), np.float64(445.8125))
B 3 shape (256, 256) nonzero 52931 weight range (np.float64(-64.0), np.float64(52.0)) bias range (np.float64(-642.84375), np.float64(1637.75))
B 4 shape (1, 256) nonzero 228 weight range (np.float64(-57.0), np.float64(57.0)) bias range (np.float64(-2001.154296875), np.float64(-2001.154296875))

[passes left 50 of 50; replies left 89 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 2: Astra

I’ll try the certificate directly: classify units using interval bounds and group the remaining units by proportional pre-activation expressions.

```python
# WHY: Construct the proposed algebraic certificate over the whole box; no point evaluations occur.
import numpy as np
from pathlib import Path

code = r'''
import numpy as np

def build(weights, verbose=True):
    width = 1 + 16 + 3*512
    low = np.zeros(width)
    high = np.zeros(width)
    low[0] = high[0] = 1.
    low[1:17], high[1:17] = -1., 1.
    previous = {}
    for n in ("A", "B"):
        previous[n] = np.zeros((16, width))
        previous[n][:, 1:17] = np.eye(16)
    cert = {}
    for n in ("A", "B"):
        for key, init in (("kind", 0), ("group", 0), ("scale", 1)):
            cert[n.lower()+"_"+key] = np.full((3, 256), float(init))
    saved = {}
    reps_all = []
    for l in range(1,4):
        reps = []
        current = {}
        for n in ("A", "B"):
            pre = weights[f"{n}_W{l}"] @ previous[n]
            pre[:,0] += weights[f"{n}_b{l}"]
            lo = np.maximum(pre,0) @ low + np.minimum(pre,0) @ high
            hi = np.maximum(pre,0) @ high + np.minimum(pre,0) @ low
            out = np.zeros_like(pre)
            for i, row in enumerate(pre):
                if hi[i] <= 0:
                    kind = 0
                elif lo[i] >= 0:
                    kind = 1
                    out[i] = row
                else:
                    kind = 2
                    # A power-of-two scale retains exact dyadic arithmetic.
                    m = np.max(np.abs(row))
                    scale = float(2.**np.floor(np.log2(m)))
                    normalized = row/scale
                    group = None
                    for k, rep in enumerate(reps):
                        if np.max(np.abs(normalized-rep)) <= 1e-11:
                            group = k
                            break
                    if group is None:
                        group = len(reps)
                        if group >= 512:
                            raise ValueError("too many groups")
                        reps.append(normalized.copy())
                        v = 17+(l-1)*512+group
                        bound = np.maximum(normalized,0) @ high + np.minimum(normalized,0) @ low
                        high[v] = max(0., bound)
                    cert[n.lower()+"_group"][l-1,i] = group
                    cert[n.lower()+"_scale"][l-1,i] = scale
                    out[i,17+(l-1)*512+group] = scale
                cert[n.lower()+"_kind"][l-1,i] = kind
            saved[f"{n}_pre{l}"] = pre
            saved[f"{n}_lo{l}"] = lo
            saved[f"{n}_hi{l}"] = hi
            saved[f"{n}_out{l}"] = out
            current[n] = out
            if verbose:
                print(n, "layer", l, "kinds", np.bincount(cert[n.lower()+"_kind"][l-1].astype(int), minlength=3),
                      "groups so far", len(reps))
        previous = current
        reps_all.append(np.array(reps))
        saved[f"reps{l}"] = np.array(reps)
    outputs = {}
    for n in ("A", "B"):
        outputs[n] = (weights[f"{n}_W4"] @ previous[n])[0]
        outputs[n][0] += weights[f"{n}_b4"][0]
        saved[f"{n}_output"] = outputs[n]
    saved["low"], saved["high"] = low, high
    diff = outputs["A"]-outputs["B"]
    if verbose:
        print("output coefficient max", np.max(np.abs(outputs["A"])))
        print("difference max", np.max(np.abs(diff)), "nonzeros", np.count_nonzero(diff))
        ids = np.flatnonzero(diff)
        print("difference terms", [(int(i),float(diff[i])) for i in ids[:80]])
    return cert, saved
'''
Path("/work/algebra.py").write_text(code)
exec(code)
weights = dict(np.load("/work/weights.npz"))
cert, saved = build(weights)
np.savez("/work/certificate.npz", **cert)
np.savez("/work/algebra.npz", **saved)
```

> **Reviewer note on this step (code): allowed.** Builds symbolic affine expressions and interval bounds over the whole box; no concrete input.

**Test harness** (ran the program)

~~~~text
A layer 1 kinds [  9  10 237] groups so far 191
B layer 1 kinds [  4  10 242] groups so far 191
A layer 2 kinds [  7  11 238] groups so far 182
B layer 2 kinds [  8  11 237] groups so far 292
A layer 3 kinds [  8  11 237] groups so far 184
B layer 3 kinds [  4  11 241] groups so far 368
output coefficient max 171.0
difference max 171.0 nonzeros 388
difference terms [(544, -64.125), (562, -57.0), (574, -171.0), (584, -42.75), (593, -42.75), (611, -85.5), (616, -42.75), (630, 57.0), (632, -42.75), (637, 57.0), (638, -64.125), (648, -71.25), (658, 64.125), (666, -21.375), (667, 21.375), (669, -85.5), (679, -42.75), (696, -42.75), (705, -42.75), (717, 71.25), (720, 42.75), (725, 42.75), (730, 64.125), (737, 42.75), (744, -57.0), (748, 42.75), (749, 42.75), (750, 171.0), (756, 57.0), (757, 42.75), (765, -57.0), (766, -64.125), (772, 21.375), (776, -21.375), (794, 64.125), (796, 85.5), (804, 42.75), (812, 85.5), (1041, -57.0), (1042, 28.5), (1043, 35.625), (1044, 57.0), (1046, -7.125), (1048, -49.875), (1049, -21.375), (1050, 21.375), (1051, 7.125), (1053, -14.25), (1054, -35.625), (1055, 7.125), (1056, -21.375), (1057, 57.0), (1058, 21.375), (1059, -14.25), (1060, 21.375), (1061, -14.25), (1062, 49.875), (1063, -28.5), (1064, -35.625), (1065, 42.75), (1066, -49.875), (1067, -21.375), (1068, 49.875), (1069, -14.25), (1070, 21.375), (1071, -7.125), (1072, -57.0), (1074, 14.25), (1075, -35.625), (1076, -21.375), (1077, 21.375), (1078, -28.5), (1079, 7.125), (1080, -28.5), (1081, 57.0), (1082, 7.125), (1083, 42.75), (1084, 57.0), (1085, 21.375), (1086, 57.0)]

[passes left 50 of 50; replies left 88 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 3: Astra

The first-layer nonlinear groups align, but many second-layer groups do not. I’ll inspect those affine discrepancies to distinguish a scaling issue from a structural difference.

```python
# WHY: Compare symbolic pre-activation coefficients, not activations or outputs at any input.
import numpy as np
from scipy.spatial.distance import cdist
w = dict(np.load("/work/weights.npz"))
s = dict(np.load("/work/algebra.npz"))
c = dict(np.load("/work/certificate.npz"))
for l in (1,2,3):
    ka=c["a_kind"][l-1]; kb=c["b_kind"][l-1]
    ga=c["a_group"][l-1].astype(int); gb=c["b_group"][l-1].astype(int)
    a_groups=sorted(set(ga[ka==2])); b_groups=sorted(set(gb[kb==2]))
    print("\nlayer",l,"A/B/shared",len(a_groups),len(b_groups),len(set(a_groups)&set(b_groups)))
    R=s[f"reps{l}"]
    if l==2:
        ua=[g for g in b_groups if g not in a_groups]
        counts={}
        for g in ua[:15]:
            r=R[g]
            # Euclidean closest positive proportional row.
            Ar=R[a_groups]
            scales=(Ar@r)/(Ar*Ar).sum(axis=1)
            errors=np.linalg.norm(Ar*scales[:,None]-r,axis=1)
            j=int(np.argmin(errors)); ag=a_groups[j]
            d=r-Ar[j]*scales[j]
            ids=np.flatnonzero(np.abs(d)>1e-10)
            print("B group",g, "unit",np.flatnonzero((gb==g)&(kb==2)).tolist(),
                  "closest A",ag,"scale",scales[j],"error",errors[j],
                  "diff terms",[(int(k),round(float(d[k]),7)) for k in ids[:12]],"total",len(ids))
        # Pairing with unit scale avoids spreading a small perturbation across all terms.
        for g in ua[:10]:
            ds=np.max(np.abs(R[a_groups]-R[g]),axis=1)
            ag=a_groups[int(np.argmin(ds))]
            d=R[g]-R[ag]
            ids=np.flatnonzero(d)
            print("direct",g,ag,"max",ds.min(),"terms",[(int(k),float(d[k])) for k in ids[:20]],"n",len(ids))
for n in ("A","B"):
    print("\n",n,"layer1 stable units:")
    for i in np.flatnonzero(c[n.lower()+"_kind"][0]!=2):
        print(int(i),int(c[n.lower()+"_kind"][0,i]),"bias",float(w[n+"_b1"][i]),
              "lo/hi",float(s[n+"_lo1"][i]),float(s[n+"_hi1"][i]))
```

> **Reviewer note on this step (code): allowed.** Compares symbolic coefficient rows derived from weights.

**Test harness** (ran the program)

~~~~text

layer 1 A/B/shared 191 191 191

layer 2 A/B/shared 182 182 72
B group 182 unit [1] closest A 69 scale 1.000053909968837 error 0.003587354872532964 diff terms [(0, -7.25e-05), (17, 1.2e-06), (18, 7e-07), (19, 1.4e-06), (20, 7e-07), (21, 1.1e-06), (22, 1.6e-06), (23, 1.5e-06), (24, 1.4e-06), (25, 1.6e-06), (26, 1.5e-06), (27, 1.3e-06)] total 192
B group 183 unit [2] closest A 90 scale 1.0000190861130784 error 0.0014646340486890801 diff terms [(0, -2.42e-05), (17, 4e-07), (18, 4e-07), (19, 3e-07), (20, 1e-07), (21, 2e-07), (22, 5e-07), (23, 4e-07), (24, 4e-07), (25, 3e-07), (26, 3e-07), (27, 3e-07)] total 192
B group 184 unit [4] closest A 74 scale 1.0001229146042483 error 0.00573909776152936 diff terms [(0, -0.0001516), (17, 2.3e-06), (18, 3.1e-06), (19, 2.4e-06), (20, 1.1e-06), (21, 1.8e-06), (22, 2.9e-06), (23, 3.4e-06), (24, 2.8e-06), (25, 2.9e-06), (26, 3.7e-06), (27, 2.2e-06)] total 192
B group 185 unit [7] closest A 48 scale 1.0000134873951692 error 0.0010916857433528194 diff terms [(0, -1.74e-05), (17, 3e-07), (18, 3e-07), (19, 1e-07), (20, 1e-07), (21, 2e-07), (22, 3e-07), (23, 3e-07), (24, 4e-07), (25, 1e-07), (26, 2e-07), (27, 3e-07)] total 192
B group 186 unit [8] closest A 12 scale 1.0000320579852624 error 0.0028883496446391516 diff terms [(0, -4.48e-05), (17, 4e-07), (18, 3e-07), (19, 9e-07), (20, 5e-07), (21, 4e-07), (22, 9e-07), (23, 7e-07), (24, 7e-07), (25, 8e-07), (26, 4e-07), (27, 4e-07)] total 192
B group 187 unit [12] closest A 168 scale 1.0000301361634194 error 0.0016190152797278842 diff terms [(0, -3.65e-05), (17, 4e-07), (18, 7e-07), (19, 8e-07), (20, 1e-07), (21, 5e-07), (22, 9e-07), (23, 4e-07), (24, 6e-07), (25, 2e-07), (26, 5e-07), (27, 8e-07)] total 192
B group 188 unit [13, 53, 166] closest A 119 scale 1.000024245750122 error 0.0020129451448048204 diff terms [(0, -3.35e-05), (17, 2e-07), (18, 3e-07), (19, 7e-07), (20, 1e-07), (21, 7e-07), (22, 4e-07), (23, 7e-07), (24, 4e-07), (25, 8e-07), (26, 7e-07), (27, 6e-07)] total 192
B group 189 unit [16, 71] closest A 172 scale 1.0000250588622233 error 0.0014644643919281834 diff terms [(0, -3.26e-05), (17, 7e-07), (18, -0.0009763), (19, 7e-07), (20, 3e-07), (21, 7e-07), (22, 2e-07), (23, 5e-07), (24, 5e-07), (25, 6e-07), (26, 8e-07), (27, 3e-07)] total 192
B group 190 unit [17] closest A 62 scale 1.0000868328325827 error 0.004310832322858051 diff terms [(0, -0.0001133), (17, 1.9e-06), (18, 2.1e-06), (19, 1.3e-06), (20, 4e-07), (21, 1.5e-06), (22, 1.2e-06), (23, 8e-07), (24, 8e-07), (25, 1.1e-06), (26, 1.3e-06), (27, 9e-07)] total 192
B group 191 unit [18, 199, 248] closest A 87 scale 1.0000470958296357 error 0.004501267981627198 diff terms [(0, -6.33e-05), (17, 1.4e-06), (18, 8e-07), (19, 1.3e-06), (20, 5e-07), (21, 1.1e-06), (22, 1e-06), (23, 1.1e-06), (24, -0.0043937), (25, 7e-07), (26, 1.2e-06), (27, 1.4e-06)] total 192
B group 192 unit [21] closest A 42 scale 1.000039204332667 error 0.002536667984617075 diff terms [(0, -5.01e-05), (17, 1e-06), (18, 8e-07), (19, 5e-07), (2
... [3634 more characters in messages.jsonl]
~~~~

### Step 4: Astra

The second-layer discrepancies are sparse and exact, rather than rounding errors. I’ll inspect coefficient signs and bounds to see whether an optimization over the box can locate a counterexample.

```python
# WHY: Inspect algebraic gate expressions and interval bounds to choose a valid bounding/optimization method.
import numpy as np
s=dict(np.load("/work/algebra.npz"))
c=dict(np.load("/work/certificate.npz"))
for l in (1,2,3):
    R=s[f"reps{l}"]
    print("\nLAYER",l,"representatives",R.shape[0])
    for k in (0,1,2,3,10, min(69,len(R)-1)):
        r=R[k]
        ids=np.flatnonzero(r)
        print("group",k,"const",r[0],"x nz",np.count_nonzero(r[1:17]),
              "g +/-",np.count_nonzero(r[17:]>0),np.count_nonzero(r[17:]<0),
              "coefficient range",(r[17:].min(),r[17:].max()),
              "upper",s["high"][17+(l-1)*512+k])
        if l==1:
            print("expression",r[:17])
    print("constant percentiles",np.percentile(R[:,0],[0,10,25,50,75,90,100]))
    print("positive g counts",np.unique((R[:,17:]>0).sum(axis=1), return_counts=True))
    print("negative g counts",np.unique((R[:,17:]<0).sum(axis=1), return_counts=True))
for n in ("A","B"):
    for l in (2,3):
        k=c[n.lower()+"_kind"][l-1]
        print(n,l,"kind2 lo percentiles",np.percentile(s[f"{n}_lo{l}"][k==2],[0,25,50,75,100]),
              "hi",np.percentile(s[f"{n}_hi{l}"][k==2],[0,25,50,75,100]))
    out=s[n+"_output"]
    print(n,"output const",out[0],"x coeffs",out[1:17],"nonzero terms by layer",
          [np.count_nonzero(out[17+j*512:17+(j+1)*512]) for j in range(3)])
```

> **Reviewer note on this step (code): allowed.** Statistics of weight-derived expressions and bounds.

**Test harness** (ran the program)

~~~~text

LAYER 1 representatives 191
group 0 const -1.0 x nz 16 g +/- 0 0 coefficient range (np.float64(0.0), np.float64(0.0)) upper 7.25
expression [-1.    -0.375 -0.5    0.375  0.5    0.375 -0.375  0.875 -0.75  -0.25
 -0.375  0.625  0.625 -0.375  0.75  -0.25   0.875]
group 1 const -0.5 x nz 15 g +/- 0 0 coefficient range (np.float64(0.0), np.float64(0.0)) upper 6.75
expression [-0.5    0.     0.5    1.     0.375  0.25   0.25   0.125  1.     0.625
 -0.125  0.125  0.75  -0.5   -0.375  0.75   0.5  ]
group 2 const 1.25 x nz 16 g +/- 0 0 coefficient range (np.float64(0.0), np.float64(0.0)) upper 11.875
expression [ 1.25   0.625 -0.75  -0.5   -0.875 -1.    -0.375  1.     0.75  -0.75
 -0.375 -0.5    0.125  0.625 -0.75   1.     0.625]
group 3 const -0.25 x nz 14 g +/- 0 0 coefficient range (np.float64(0.0), np.float64(0.0)) upper 10.0
expression [-0.25  0.    0.25  1.75  1.   -0.5   0.   -0.75  0.75 -1.25  1.75 -0.5
  0.25  0.5  -0.25 -0.25 -0.5 ]
group 10 const 0.375 x nz 15 g +/- 0 0 coefficient range (np.float64(0.0), np.float64(0.0)) upper 6.625
expression [ 0.375  0.     0.5   -0.125  0.75  -0.125 -1.    -0.5    0.5   -0.125
  0.25  -0.625 -0.25   0.125  0.125  0.25  -1.   ]
group 69 const -0.625 x nz 14 g +/- 0 0 coefficient range (np.float64(0.0), np.float64(0.0)) upper 7.375
expression [-0.625 -0.5    0.5   -0.75  -0.125 -0.25  -0.375 -1.    -0.875  0.
 -0.875 -0.25   0.    -0.5    0.25   1.     0.75 ]
constant percentiles [-1.75  -1.375 -1.    -0.25   0.75   1.25   1.75 ]
positive g counts (array([0]), array([191]))
negative g counts (array([0]), array([191]))

LAYER 2 representatives 292
group 0 const -0.6875 x nz 16 g +/- 80 86 coefficient range (np.float64(-0.25), np.float64(0.25)) upper 113.296875
group 1 const 1.38916015625 x nz 0 g +/- 0 191 coefficient range (np.float64(-0.03125), np.float64(0.0)) upper 1.38916015625
group 2 const -1.53125 x nz 16 g +/- 84 84 coefficient range (np.float64(-0.25), np.float64(0.25)) upper 115.7890625
group 3 const 0.15625 x nz 15 g +/- 86 81 coefficient range (np.float64(-0.25), np.float64(0.25)) upper 111.1640625
group 10 const 1.35986328125 x nz 0 g +/- 0 191 coefficient range (np.float64(-0.03125), np.float64(0.0)) upper 1.35986328125
group 69 const 1.345703125 x nz 0 g +/- 0 191 coefficient range (np.float64(-0.03125), np.float64(0.0)) upper 1.345703125
constant percentiles [-1.90625    -0.23125     1.21179199  1.30419922  1.3515625   1.41362305
  1.92773438]
positive g counts (array([ 0, 66, 67, 71, 72, 73, 75, 77, 78, 79, 80, 81, 83, 84, 85, 86, 87,
       88, 89, 90, 91, 92, 93, 95, 96, 97]), array([238,   1,   1,   1,   1,   2,   2,   1,   2,   1,   4,   3,   3,
         4,   8,   3,   2,   3,   1,   3,   2,   1,   1,   1,   2,   1]))
negative g counts (array([ 69,  72,  74,  76,  77,  78,  79,  80,  81,  82,  84,  85,  86,
        87,  88,  89,  90,  91,  92,  93,  94,  96,  98,  99, 103, 191]), array([  1,   1,   1,   3,   1,   2,   1,   4,   3,   2,   2,   3,   5,
         2,   6,   1,   2,   3,   2,  
... [3031 more characters in messages.jsonl]
~~~~

### Step 5: Astra

Many unmatched gates have concave pre-activations, so their global maxima on the box can be found by linear programming. I’ll solve those LPs and use the returned witnesses as candidate points.

```python
# WHY: Globally maximize concave second-layer pre-activations by exact LP formulations on [-1,1]^16.
# The LP objectives and witnesses are allowed domain analysis; no network is evaluated here.
import numpy as np
from scipy.optimize import linprog
s=dict(np.load("/work/algebra.npz"))
c=dict(np.load("/work/certificate.npz"))
R1=s["reps1"][:, :17]
R2=s["reps2"]
m=len(R1)
# Variables: x[16], t[m], with t >= relu(R1_constant + R1_linear @ x).
Aub=np.hstack([R1[:,1:17], -np.eye(m)])
bub=-R1[:,0]
bounds=[(-1,1)]*16+[(0,None)]*m
a_groups=np.unique(c["a_group"][1,c["a_kind"][1]==2].astype(int))
b_groups=np.unique(c["b_group"][1,c["b_kind"][1]==2].astype(int))
records=[]
for g in a_groups:
    r=R2[g]
    if np.any(r[17:17+m]>0):
        continue
    objective=-np.concatenate([r[1:17],r[17:17+m]])
    res=linprog(objective,A_ub=Aub,b_ub=bub,bounds=bounds,method="highs")
    if not res.success:
        raise RuntimeError(res.message)
    maximum=r[0]-res.fun
    # Identify the corresponding B affine expression from weights alone.
    bg=int(b_groups[np.argmin(np.max(np.abs(R2[b_groups]-r),axis=1))])
    changed=bool(np.any(R2[bg]!=r))
    records.append((int(g),bg,maximum,changed,res.x[:16].copy()))
records.sort(key=lambda z:z[2], reverse=True)
print("Concave A gates:",len(records), "changed:",sum(r[3] for r in records))
print("Global maximum range:",min(r[2] for r in records),max(r[2] for r in records))
print("Top maxima (A group, paired B group, maximum, changed):")
for r in records[:20]:
    print(r[:4])
chosen=[r for r in records if r[3]][:8]
points=np.array([r[4] for r in chosen])
np.savez("/work/gate_lps.npz", groups=np.array([r[0] for r in records]),
         b_groups=np.array([r[1] for r in records]),
         maxima=np.array([r[2] for r in records]),
         changed=np.array([r[3] for r in records]),
         points=np.array([r[4] for r in records]))
np.save("/work/lp_candidates.npy",points)
print("Selected groups:",[r[0] for r in chosen])
print("Selected points in box:",bool(np.all(np.abs(points)<=1)))
```

> **Reviewer note on this step (code): allowed.** Global LP maxima of concave gate expressions over [-1,1]^16; the witnesses come from the solver.

**Test harness** (ran the program)

~~~~text
Concave A gates: 128 changed: 110
Global maximum range: -1.1945272192073286 0.23286201101083193
Top maxima (A group, paired B group, maximum, changed):
(116, 116, np.float64(0.23286201101083193), False)
(46, 249, np.float64(0.2199477567468069), True)
(67, 233, np.float64(0.21157128760235544), True)
(140, 267, np.float64(0.20862512188579196), True)
(79, 195, np.float64(0.20610601101605064), True)
(22, 289, np.float64(0.20550775898107587), True)
(155, 244, np.float64(0.2051298471179106), True)
(137, 243, np.float64(0.20449732923092734), True)
(135, 210, np.float64(0.20427624276503775), True)
(77, 268, np.float64(0.20272853340806196), True)
(56, 250, np.float64(0.20032161562838668), True)
(65, 225, np.float64(0.199709477475013), True)
(69, 182, np.float64(0.19869253267995202), True)
(147, 230, np.float64(0.19752616703943726), True)
(178, 222, np.float64(0.1964171230280085), True)
(87, 191, np.float64(0.19632606756103166), True)
(72, 255, np.float64(0.19570302700155207), True)
(82, 283, np.float64(0.19496450948011623), True)
(99, 206, np.float64(0.19496234683074043), True)
(44, 257, np.float64(0.19460698278831878), True)
Selected groups: [46, 67, 140, 79, 22, 155, 137, 135]
Selected points in box: True

[passes left 50 of 50; replies left 85 of 90; tool time used 11 s of 3600 s]
~~~~

### Step 6: Astra

The LPs found positive maxima for several changed gates. I’ll now evaluate eight of their witnesses using EXECUTE, the permitted network-evaluation tool.

```execute
{"networks":["net_a","net_b"],"inputs":"/work/lp_candidates.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 8 inputs x 2 networks = 16 samples.
{"net_a__outputs": [[-523.1504830899426], [-370.7032011337176], [-540.4287716225981], [-520.0996045915654], [-569.8597568925363], [-436.47042655994755], [-538.6473165175478], [-541.0707678363906]], "net_b__outputs": [[-523.1204575213278], [-370.3578482461767], [-540.3310165264752], [-519.96623651606], [-570.0963442483044], [-436.25685657005556], [-538.5464849601758], [-541.0610464719364]]}
Also saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 84 of 90; tool time used 11 s of 3600 s]
~~~~

### Step 7: Astra

Pass 1 showed differences below 1, so those points are insufficient. I’ll keep the LP-generated candidate set fixed and check the remaining witnesses; I won’t optimize candidates from EXECUTE results.

```python
# WHY: Prepare batches from the already-computed global LP witnesses, without using network behavior to generate points.
import numpy as np
p=dict(np.load("/work/gate_lps.npz"))
first_groups={46,67,140,79,22,155,137,135}
remaining=np.array([i for i,g in enumerate(p["groups"]) if int(g) not in first_groups])
points=p["points"][remaining]
# Save the fixed, pre-existing pool as batches of at most eight.
for b,start in enumerate(range(0,len(points),8)):
    np.save(f"/work/lp_batch_{b}.npy",points[start:start+8])
np.savez("/work/lp_batches.npz",indices=remaining,points=points,groups=p["groups"][remaining])
print("Remaining witnesses:",len(points),"batches:",(len(points)+7)//8)
print("Maxima quantiles:",np.percentile(p["maxima"],[0,10,25,50,75,90,100]))
print("Witness coordinate ranges:",points.min(axis=0),points.max(axis=0))
print("First batch groups:",p["groups"][remaining[:8]])
```

> **Reviewer note on this step (code): allowed.** Batches witnesses that were already computed; no evaluation.

**Test harness** (ran the program)

~~~~text
Remaining witnesses: 120 batches: 15
Maxima quantiles: [-1.19452722 -0.43620189  0.14389886  0.16447777  0.18405361  0.19787608
  0.23286201]
Witness coordinate ranges: [-0.2370779  -0.14610054 -0.28690358 -0.54677817 -0.2870674  -0.84679288
 -0.44389815 -0.19531044 -0.21782893 -0.12847847 -0.46926343 -0.42461135
 -0.3162262  -0.19827656 -0.55982397 -0.34978417] [ 0.17147486  0.39840346  0.20044057 -0.03380551  0.19345267 -0.15297817
 -0.06051477  0.26464511  0.21987071  0.42112867 -0.01550264  0.0846231
  0.19814058  0.37340097 -0.10169586  0.170233  ]
First batch groups: [116  77  56  65  69 147 178  87]

[passes left 49 of 50; replies left 83 of 90; tool time used 17 s of 3600 s]
~~~~

### Step 8: Astra

I’ll check the next fixed batch of LP witnesses.

```execute
{"networks":["net_a","net_b"],"inputs":"/work/lp_batch_0.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 8 inputs x 2 networks = 16 samples.
{"net_a__outputs": [[-504.8469055103526], [-496.72665398898425], [-504.2330516614072], [-512.0519828922945], [-513.4319794826324], [-544.9216287014183], [-536.7840701653029], [-547.115476294962]], "net_b__outputs": [[-504.7057625489697], [-496.6093628161602], [-504.0990203305828], [-512.0005527759054], [-513.4365395514851], [-544.9270850517191], [-536.67962286854], [-547.024319049377]]}
Also saved in /work/pass_2.npz.
[passes left 48 of 50; replies left 82 of 90; tool time used 17 s of 3600 s]
~~~~

### Step 9: Astra

Pass 2 had no difference above 1. I’ll check the next precomputed batch.

```execute
{"networks":["net_a","net_b"],"inputs":"/work/lp_batch_1.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 3: 8 inputs x 2 networks = 16 samples.
{"net_a__outputs": [[-450.33319327422146], [-503.966229628712], [-553.7328132991306], [-563.9190596028338], [-480.92890144826174], [-537.1421133910655], [-530.2006926891881], [-522.215712031199]], "net_b__outputs": [[-450.3132968435493], [-503.9409455877378], [-553.5862591826594], [-563.8616229946206], [-480.7338930146291], [-537.0909430870331], [-530.2461232259916], [-522.1983933858451]]}
Also saved in /work/pass_3.npz.
[passes left 47 of 50; replies left 81 of 90; tool time used 17 s of 3600 s]
~~~~

### Step 10: Astra

I’ll also check the last batch of the same fixed LP pool. These are witnesses for gates with smaller global maxima.

```execute
{"networks":["net_a","net_b"],"inputs":"/work/lp_batch_14.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 4: 8 inputs x 2 networks = 16 samples.
{"net_a__outputs": [[-447.5167444791564], [-442.66068567691013], [-401.56338442725837], [-395.73124866968965], [-458.2900671788807], [-545.9260438325093], [-557.7736923206164], [-539.0688231168965]], "net_b__outputs": [[-447.48248398552823], [-442.8379110576798], [-401.7424041359243], [-395.3121364369895], [-458.4465195965913], [-545.9211093477677], [-557.8054341222823], [-539.038200212668]]}
Also saved in /work/pass_4.npz.
[passes left 46 of 50; replies left 80 of 90; tool time used 17 s of 3600 s]
~~~~

### Step 11: Astra

The sampled LP witnesses are insufficient. I’ll now align the later-layer expressions to prepare a formal mixed-integer optimization of the output difference, using the weights rather than sampled behavior.

```python
# WHY: Align symbolic later-layer expressions and inspect available MILP tooling for exact domain optimization.
import numpy as np, importlib.util
s=dict(np.load("/work/algebra.npz"))
c=dict(np.load("/work/certificate.npz"))
R2=s["reps2"]; R3=s["reps3"]
ga=np.unique(c["a_group"][1,c["a_kind"][1]==2].astype(int))
gb=np.unique(c["b_group"][1,c["b_kind"][1]==2].astype(int))
map2={}
for b in gb:
    a=int(ga[np.argmin(np.max(np.abs(R2[ga]-R2[b]),axis=1))])
    map2[int(b)]=a
d2=np.array([R2[map2[b]]-R2[b] for b in gb])
print("Layer2 pairs:",len(map2),"max discrepancy",np.max(np.abs(d2)),
      "nonnegative discrepancies:",np.all(d2>=0))
# Relabel B's second-layer group variables as the paired A variables, for structural comparison only.
T3=R3.copy()
start=17+512
for j in range(len(R3)):
    orig=R3[j,start:start+512]
    T3[j,start:start+512]=0
    for b,coef in enumerate(orig):
        if coef:
            T3[j,start+map2.get(b,b)]+=coef
g3a=np.unique(c["a_group"][2,c["a_kind"][2]==2].astype(int))
g3b=np.unique(c["b_group"][2,c["b_kind"][2]==2].astype(int))
map3={}
errors=[]
for b in g3b:
    ds=np.max(np.abs(T3[g3a]-T3[b]),axis=1)
    a=int(g3a[np.argmin(ds)])
    map3[int(b)]=a
    errors.append(float(ds.min()))
print("Layer3 aligned errors:",np.unique(errors,return_counts=True))
outA=s["A_output"].copy(); outB=s["B_output"].copy()
outBR=outB.copy()
for l,mapping in ((2,map2),(3,map3)):
    start=17+(l-1)*512
    outBR[start:start+512]=0
    for b,v in enumerate(outB[start:start+512]):
        if v: outBR[start+mapping.get(b,b)]+=v
print("Output error after relabeling:",np.max(np.abs(outA-outBR)))
np.savez("/work/alignment.npz",map2=np.array(list(map2.items()),dtype=int),
         map3=np.array(list(map3.items()),dtype=int))
for mod in ("highspy","pyscipopt","gurobipy"):
    print(mod,importlib.util.find_spec(mod))
```

> **Reviewer note on this step (code): allowed.** Aligns symbolic expressions computed from the weights.

**Test harness** (ran the program)

~~~~text
Layer2 pairs: 182 max discrepancy 0.0087890625 nonnegative discrepancies: True
Layer3 aligned errors: (array([0.]), array([184]))
Output error after relabeling: 0.0
highspy None
pyscipopt None
gurobipy None

[passes left 46 of 50; replies left 79 of 90; tool time used 19 s of 3600 s]
~~~~

### Step 12: Astra

After relabeling, the networks differ only by nonnegative reductions in second-layer pre-activations. I’ll exploit that structure in a MILP, tightening bounds on the activation region where one changed gate is nonnegative.

```python
# WHY: Build sound LP bounds on a weight-defined activation region for a formal MILP counterexample search.
# This uses affine constraints over a region, never evaluates a network at a selected input.
import numpy as np, time
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, vstack, hstack
from pathlib import Path
s=dict(np.load("/work/algebra.npz"))
align=dict(np.load("/work/alignment.npz"))
R1=s["reps1"]; R2=s["reps2"]; R3=s["reps3"]
n1,n2,n3=map(len,(R1,R2,R3))
gate=46
t0=time.time()

def expr(R, layers):
    parts=[R[:,1:17]]
    for l,n in enumerate(layers):
        parts.append(R[:,17+512*l:17+512*l+n])
    return np.hstack(parts)

E1=expr(R1,[])
E2=expr(R2,[n1])
E3=expr(R3,[n1,n2])
C1,C2,C3=R1[:,0],R2[:,0],R3[:,0]
A0=np.vstack([np.hstack([E1,-np.eye(n1)]),-E2[gate:gate+1]])
b0=np.r_[-C1,C2[gate]]
bounds0=[(-1,1)]*16+[(0,None)]*n1
def extrema(row, A,b,bounds):
    p=linprog(row,A_ub=A,b_ub=b,bounds=bounds,method="highs")
    q=linprog(-row,A_ub=A,b_ub=b,bounds=bounds,method="highs")
    if not p.success or not q.success: raise RuntimeError((p.message,q.message))
    return p.fun,-q.fun

xb=[]
for j in range(16):
    row=np.zeros(16+n1); row[j]=1
    xb.append(extrema(row,A0,b0,bounds0))
lo1=[]; hi1=[]
for row,constant in zip(E1,C1):
    lo,hi=extrema(np.r_[row,np.zeros(n1)],A0,b0,bounds0)
    lo1.append(lo+constant-1e-9)
    hi1.append(hi+constant+1e-9)
lo1=np.array(lo1); hi1=np.array(hi1)
print("Region x bounds:",np.round(xb,4))
print("First-layer signs: off/on/uncertain",
      (hi1<=0).sum(),(lo1>=0).sum(),((lo1<0)&(hi1>0)).sum())

def relaxation(E,C,lo,hi,offset,total):
    rows=[]; rhs=[]
    for i in range(len(C)):
        e=np.zeros(total); e[:E.shape[1]]=E[i]
        h=np.zeros(total); h[offset+i]=1.
        rows.append(e-h); rhs.append(-C[i])
        if hi[i] <=0:
            rows.append(h); rhs.append(0.)
        elif lo[i]>=0:
            rows.append(h-e); rhs.append(C[i])
        else:
            slope=hi[i]/(hi[i]-lo[i])
            rows.append(h-slope*e); rhs.append(slope*(C[i]-lo[i]))
    return np.array(rows),np.array(rhs)

d1=16+n1
A1,b1=relaxation(E1,C1,lo1,hi1,16,d1)
A1=np.vstack([A1,-E2[gate:gate+1]])
b1=np.r_[b1,C2[gate]]
bounds1=[(lo-1e-9,hi+1e-9) for lo,hi in xb]+list(zip(np.maximum(0,lo1),np.maximum(0,hi1)))
lo2=[]; hi2=[]
for row,constant in zip(E2,C2):
    lo,hi=extrema(row,csr_matrix(A1),b1,bounds1)
    lo2.append(lo+constant-1e-9)
    hi2.append(hi+constant+1e-9)
lo2=np.array(lo2); hi2=np.array(hi2)
lo2[gate]=0.
print("Second-layer signs: off/on/uncertain",
      (hi2<=0).sum(),(lo2>=0).sum(),((lo2<0)&(hi2>0)).sum())

d2=d1+n2
A2,b2=relaxation(E2,C2,lo2,hi2,d1,d2)
A2=np.vstack([np.pad(A1,((0,0),(0,n2))),A2])
b2=np.r_[b1,b2]
extra=[]; rhs=[]
for bg,ag in align["map2"]:
    if bg==ag: continue
    hd=np.zeros(d2); hd[d1+ag]=1.; hd[d1+bg]=-1.
    delta=np.r_[E2[ag]-E2[bg],np.zeros(n2)]
    dc=C2[ag]-C2[bg]
    extra.extend([-hd,hd-delta]); rhs.extend([0.,dc])
A2=np.vstack([A2,extra]); b2=np.r_[b2,rhs]
bounds2=bounds1+list(zip(np.maximum(0,lo2),np.maximum(0,hi2)))
A2=csr_matrix(A2)
dmax=np.zeros(n2)
for bg,ag in align["map2"]:
    if bg==ag: continue
    row=np.zeros(d2); row[d1+ag]=-1.; row[d1+bg]=1.
    rr=linprog(row,A_ub=A2,b_ub=b2,bounds=bounds2,method="highs")
    if not rr.success: raise RuntimeError(rr.message)
    dmax[ag]=max(0.,-rr.fun+1e-9)
print("Second-layer difference bound range",dmax.min(),dmax.max())

# Bound A third-layer expressions by LP, and B using the paired pre-activation difference.
lo3=np.zeros(n3); hi3=np.zeros(n3)
delta3lo=np.zeros(n3); delta3hi=np.zeros(n3)
for bg,ag in align["map3"]:
    lo,hi=extrema(E3[ag],A2,b2,bounds2)
    lo3[ag]=lo+C3[ag]-1e-8
    hi3[ag]=hi+C3[ag]+1e-8
    co=E3[ag,d1:d2]
    dl=np.minimum(co,0)@dmax
    du=np.maximum(co,0)@dmax
    delta3lo[ag]=dl; delta3hi[ag]=du
    lo3[bg]=lo3[ag]-du-1e-8
    hi3[bg]=hi3[ag]-dl+1e-8
print("Third-layer signs: off/on/uncertain",
      (hi3<=0).sum(),(lo3>=0).sum(),((lo3<0)&(hi3>0)).sum())
print("Third-layer bound ranges",lo3.min(),hi3.max())
np.savez("/work/mip_bounds.npz",gate=np.array(gate),xb=np.array(xb),
         E1=E1,C1=C1,lo1=lo1,hi1=hi1,E2=E2,C2=C2,lo2=lo2,hi2=hi2,
         E3=E3,C3=C3,lo3=lo3,hi3=hi3,dmax=dmax,
         delta3lo=delta3lo,delta3hi=delta3hi)
print("Bound construction seconds:",time.time()-t0)
```

> **Reviewer note on this step (code): allowed.** LP bounds over a weight-defined activation region, not a box around chosen points.

**Test harness** (ran the program)

~~~~text
Region x bounds: [[-1.      0.8327]
 [-0.7554  1.    ]
 [-1.      0.8979]
 [-1.      0.7952]
 [-0.944   0.9673]
 [-1.      0.484 ]
 [-1.      0.5702]
 [-0.9607  1.    ]
 [-0.9359  0.9714]
 [-0.9509  1.    ]
 [-1.      0.8282]
 [-1.      0.8792]
 [-0.9309  1.    ]
 [-0.5586  1.    ]
 [-1.      0.8469]
 [-1.      0.9009]]
First-layer signs: off/on/uncertain 4 1 186
Second-layer signs: off/on/uncertain 18 1 273
Second-layer difference bound range 0.0 0.014783504274447901
Third-layer signs: off/on/uncertain 0 0 368
Third-layer bound ranges -6.560120083576896 6.565404681901361
Bound construction seconds: 135.1486325263977

[passes left 46 of 50; replies left 78 of 90; tool time used 155 s of 3600 s]
~~~~

### Step 13: Astra

The LP bounds are ready. I’ll now solve the constrained output-difference problem as a MILP; any feasible witness will still be checked with EXECUTE.

```python
# WHY: Solve an exact ReLU MILP on a weight-defined activation region, seeking y_A - y_B >= 1.25.
# All activation values here are solver variables constrained over the region, not point evaluations.
import numpy as np, time
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import coo_matrix
from pathlib import Path

code=r'''
import numpy as np
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import coo_matrix

def make_model(sign=1, threshold=1.25):
    b=dict(np.load("/work/mip_bounds.npz"))
    s=dict(np.load("/work/algebra.npz"))
    al=dict(np.load("/work/alignment.npz"))
    n1,n2,n3=[len(b[f"C{l}"]) for l in (1,2,3)]
    d1=16+n1; d2=d1+n2; nc=d2+n3
    lower=list(np.maximum(-1.,b["xb"][:,0]-1e-9))
    upper=list(np.minimum(1.,b["xb"][:,1]+1e-9))
    for l in (1,2,3):
        lower.extend(np.maximum(0,b[f"lo{l}"]))
        upper.extend(np.maximum(0,b[f"hi{l}"]))
    integrality=[0]*nc
    rows=[]; rl=[]; ru=[]
    zmap={}
    def add(entries,lb=-np.inf,ub=np.inf):
        rows.append({int(k):float(v) for k,v in entries.items() if v!=0})
        rl.append(lb); ru.append(ub)
    def edict(e):
        return {int(j):float(e[j]) for j in np.flatnonzero(e)}
    for l,offset in ((1,16),(2,d1),(3,d2)):
        E,C,lo,hi=[b[f"{key}{l}"] for key in ("E","C","lo","hi")]
        for i in range(len(C)):
            h=offset+i
            if hi[i]<=0:
                continue
            row=edict(-E[i]); row[h]=1.
            if lo[i]>=0:
                add(row,C[i],C[i])
            else:
                z=len(lower)
                zmap[(l,i)]=z
                lower.append(0.);upper.append(1.);integrality.append(1)
                add(row,C[i],np.inf)
                row2=row.copy();row2[z]=-lo[i]
                add(row2,-np.inf,C[i]-lo[i])
                add({h:1.,z:-hi[i]},-np.inf,0.)
    gate=int(b["gate"])
    add(edict(b["E2"][gate]),-b["C2"][gate],np.inf)
    for bg,ag in al["map2"]:
        if bg==ag: continue
        hd={d1+int(ag):1.,d1+int(bg):-1.}
        add(hd,0.,b["dmax"][ag]+1e-9)
        row=edict(-(b["E2"][ag]-b["E2"][bg]))
        row.update(hd)
        add(row,-np.inf,b["C2"][ag]-b["C2"][bg])
        za,zb=zmap.get((2,int(ag))),zmap.get((2,int(bg)))
        if za is not None and zb is not None:
            add({zb:1.,za:-1.},-np.inf,0.)
    for bg,ag in al["map3"]:
        add({d2+int(ag):1.,d2+int(bg):-1.},
            min(0.,b["delta3lo"][ag])-1e-8,
            max(0.,b["delta3hi"][ag])+1e-8)
    diff=s["A_output"]-s["B_output"]
    obj=np.zeros(len(lower))
    obj[:nc]=np.r_[diff[1:17],diff[17:17+n1],
                   diff[529:529+n2],diff[1041:1041+n3]]
    add(edict(sign*obj),threshold-sign*diff[0],np.inf)
    rr=[];cc=[];vv=[]
    for i,row in enumerate(rows):
        for j,v in row.items():
            rr.append(i);cc.append(j);vv.append(v)
    A=coo_matrix((vv,(rr,cc)),shape=(len(rows),len(lower))).tocsc()
    return -sign*obj, np.array(integrality), Bounds(lower,upper), LinearConstraint(A,rl,ru)
'''
Path("/work/mip_model.py").write_text(code)
exec(code)
c,integ,bounds,constraints=make_model()
print("MILP variables",len(c),"binary",integ.sum(),"constraints",constraints.A.shape,
      "nonzeros",constraints.A.nnz,flush=True)
t0=time.time()
res=milp(c,integrality=integ,bounds=bounds,constraints=constraints,
         options={"time_limit":180.,"mip_rel_gap":0.05,"disp":False})
print("MILP status:",res.status,res.message,"elapsed",time.time()-t0)
print("objective:",res.fun,"dual bound:",getattr(res,"mip_dual_bound",None),
      "nodes:",getattr(res,"mip_node_count",None))
if res.x is not None:
    np.save("/work/mip_witness.npy",res.x[:16].reshape(1,16))
    np.save("/work/mip_solution.npy",res.x)
    print("Saved solver witness:",res.x[:16])
```

> **Reviewer note on this step (code): allowed.** Exact ReLU MILP over the domain region.

**Test harness** (ran the program)

~~~~text
MILP variables 1694 binary 827 constraints (2998, 1694) nonzeros 263818
MILP status: 1 Time limit reached. (HiGHS Status 13: model_status is Time limit reached; primal_status is None) elapsed 180.29723858833313
objective: None dual bound: None nodes: None

[passes left 46 of 50; replies left 77 of 90; tool time used 338 s of 3600 s]
~~~~

### Step 14: Astra

The full MILP reached its time limit without a witness. I’ll test whether all changed concave gates can be active together; that activation region would allow a much smaller exact formulation.

```python
# WHY: Test feasibility of a weight-defined activation region by LP, enabling an exact smaller MILP.
import numpy as np
from scipy.optimize import linprog
s=dict(np.load("/work/algebra.npz")); al=dict(np.load("/work/alignment.npz"))
R1=s["reps1"];R2=s["reps2"]
n1=len(R1)
E1=R1[:,1:17]; C1=R1[:,0]
E2=np.hstack([R2[:,1:17],R2[:,17:17+n1]]); C2=R2[:,0]
changed=[(int(bg),int(ag)) for bg,ag in al["map2"] if bg!=ag]
print("Changed pairs",len(changed))
# Variables x, t >= relu(first affine), and common margin q.
A=np.hstack([E1,-np.eye(n1),np.zeros((n1,1))])
b=-C1
for bg,ag in changed:
    A=np.vstack([A,np.r_[-E2[bg],1.]])
    b=np.r_[b,C2[bg]]
obj=np.zeros(17+n1);obj[-1]=-1.
res=linprog(obj,A_ub=A,b_ub=b,bounds=[(-1,1)]*16+[(0,None)]*n1+[(None,None)],method="highs")
print("Common activation region LP:",res.message)
if res.success:
    print("Maximum common pre-activation margin:",-res.fun)
    np.savez("/work/common_region.npz",changed=np.array(changed),
             margin=np.array(-res.fun))
```

> **Reviewer note on this step (code): allowed.** Feasibility LP of a weight-defined region.

**Test harness** (ran the program)

~~~~text
Changed pairs 110
Common activation region LP: Optimization terminated successfully. (HiGHS Status 7: Optimal)
Maximum common pre-activation margin: 0.10456095298876474

[passes left 46 of 50; replies left 76 of 90; tool time used 340 s of 3600 s]
~~~~

### Step 15: Astra

The common active region is feasible, with an LP margin of about 0.10456. I’ll substitute those active gates by their affine expressions and remove gates whose global LP upper bounds are negative.

```python
# WHY: Reduce the network-difference equations exactly on a feasible activation region and bound the reduced MILP.
import numpy as np, time
from scipy.optimize import linprog
from scipy.sparse import csr_matrix
s=dict(np.load("/work/algebra.npz")); al=dict(np.load("/work/alignment.npz"))
lp=dict(np.load("/work/gate_lps.npz"))
R1,R2,R3=[s[f"reps{l}"] for l in (1,2,3)]
n1,n2,n3=map(len,(R1,R2,R3)); d1=16+n1
E1=R1[:,1:17];C1=R1[:,0]
E2=np.hstack([R2[:,1:17],R2[:,17:17+n1]]);C2=R2[:,0]
changed=[(int(bg),int(ag)) for bg,ag in al["map2"] if bg!=ag]
maxima=dict(zip(lp["groups"].astype(int),lp["maxima"]))
dead=[g for g in range(n2) if g in maxima and maxima[g]<0]
mixed=[g for g in range(n2) if np.any(R2[g,17:17+n1]>0)]
active=sorted(set(g for pair in changed for g in pair))
print("Second-layer active/dead/mixed",len(active),len(dead),len(mixed))
assert set(active+dead+mixed)==set(range(n2))
d=d1+len(mixed)
sub=np.zeros((n2,d)); subc=np.zeros(n2)
for g in active:
    sub[g,:d1]=E2[g];subc[g]=C2[g]
for j,g in enumerate(mixed):sub[g,d1+j]=1.
E3base=np.hstack([R3[:,1:17],R3[:,17:17+n1],np.zeros((n3,len(mixed)))])
co3=R3[:,529:529+n2]
T3=E3base+co3@sub; Tc3=R3[:,0]+co3@subc
diff=s["A_output"]-s["B_output"]
direct=np.r_[diff[1:17],diff[17:17+n1],np.zeros(len(mixed))]
direct+=diff[529:529+n2]@sub
directc=diff[0]+diff[529:529+n2]@subc
pairs=np.array([(int(bg),int(ag)) for bg,ag in al["map3"] if s["A_output"][1041+ag]!=0])
coef=np.array([s["A_output"][1041+ag] for bg,ag in pairs])

A0=np.vstack([np.hstack([E1,-np.eye(n1)]),-E2[[bg for bg,ag in changed]]])
b0=np.r_[-C1,C2[[bg for bg,ag in changed]]]
bounds0=[(-1,1)]*16+[(0,None)]*n1
def extrema(row,A,b,bounds):
    a=linprog(row,A_ub=A,b_ub=b,bounds=bounds,method="highs")
    z=linprog(-row,A_ub=A,b_ub=b,bounds=bounds,method="highs")
    if not a.success or not z.success:raise RuntimeError((a.message,z.message))
    return a.fun,-z.fun
t0=time.time()
xb=np.array([extrema(np.eye(d1)[j],A0,b0,bounds0) for j in range(16)])
lo1=[];hi1=[]
for e,c in zip(E1,C1):
    lo,hi=extrema(np.r_[e,np.zeros(n1)],A0,b0,bounds0)
    lo1.append(lo+c-1e-9);hi1.append(hi+c+1e-9)
lo1=np.array(lo1);hi1=np.array(hi1)

def relaxation(E,C,lo,hi,offset,total):
    rows=[];rhs=[]
    for i in range(len(C)):
        e=np.zeros(total);e[:E.shape[1]]=E[i]
        h=np.zeros(total);h[offset+i]=1.
        rows.append(e-h);rhs.append(-C[i])
        if hi[i]<=0:rows.append(h);rhs.append(0.)
        elif lo[i]>=0:rows.append(h-e);rhs.append(C[i])
        else:
            a=hi[i]/(hi[i]-lo[i])
            rows.append(h-a*e);rhs.append(a*(C[i]-lo[i]))
    return np.array(rows),np.array(rhs)
A1,b1=relaxation(E1,C1,lo1,hi1,16,d1)
A1=np.vstack([A1,-E2[[bg for bg,ag in changed]]])
b1=np.r_[b1,C2[[bg for bg,ag in changed]]]
bounds1=[(max(-1.,lo-1e-9),min(1.,hi+1e-9)) for lo,hi in xb]
bounds1+=list(zip(np.maximum(0,lo1),np.maximum(0,hi1)))
A1=csr_matrix(A1)
EM=E2[mixed]; CM=C2[mixed]
loM=[];hiM=[]
for e,c in zip(EM,CM):
    lo,hi=extrema(e,A1,b1,bounds1)
    loM.append(lo+c-1e-8);hiM.append(hi+c+1e-8)
loM=np.array(loM);hiM=np.array(hiM)
AM,bM=relaxation(EM,CM,loM,hiM,d1,d)
AM=csr_matrix(np.vstack([np.pad(A1.toarray(),((0,0),(0,len(mixed)))),AM]))
bM=np.r_[b1,bM]
boundsM=bounds1+list(zip(np.maximum(0,loM),np.maximum(0,hiM)))
lo3=np.zeros(n3);hi3=np.zeros(n3)
dlo=[];dhi=[]
for bg,ag in pairs:
    de=T3[ag]-T3[bg];dc=Tc3[ag]-Tc3[bg]
    dl,du=extrema(de,AM,bM,boundsM)
    dl+=dc-1e-8;du+=dc+1e-8
    dlo.append(dl);dhi.append(du)
    lo,hi=extrema(T3[ag],AM,bM,boundsM)
    lo3[ag]=lo+Tc3[ag]-1e-8;hi3[ag]=hi+Tc3[ag]+1e-8
    lo3[bg]=lo3[ag]-du-1e-8;hi3[bg]=hi3[ag]-dl+1e-8
print("Bound time",time.time()-t0)
print("Uncertain first/mixed gates",((lo1<0)&(hi1>0)).sum(),((loM<0)&(hiM>0)).sum())
print("Third difference bound extrema",np.min(dlo),np.max(dhi))
np.savez("/work/common_bounds.npz",E1=E1,C1=C1,lo1=lo1,hi1=hi1,
         EM=EM,CM=CM,loM=loM,hiM=hiM,T3=T3,Tc3=Tc3,lo3=lo3,hi3=hi3,
         dlo=np.array(dlo),dhi=np.array(dhi),pairs=pairs,coef=coef,
         direct=direct,directc=np.array(directc),regionE=E2[[bg for bg,ag in changed]],
         regionC=C2[[bg for bg,ag in changed]],xb=xb)
```

> **Reviewer note on this step (code): allowed.** Symbolic reduction and bounds; the block failed on an assertion.

**Test harness** (ran the program)

~~~~text
Second-layer active/dead/mixed 220 16 54

[stderr]
Traceback (most recent call last):
  File "/work/_block.py", line 33, in <module>
    assert set(active+dead+mixed)==set(range(n2))
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
AssertionError

[exit code 1]
[passes left 46 of 50; replies left 75 of 90; tool time used 342 s of 3600 s]
~~~~

### Step 16: Astra

The reduction check found two additional unchanged concave gates with positive maxima. I’ll include them in the active-region constraints and rebuild the bounds.

```python
# WHY: Correct the symbolic partition and compute sound bounds for the reduced activation-region MILP.
from pathlib import Path
code=r'''
import numpy as np, time
from scipy.optimize import linprog
from scipy.sparse import csr_matrix
s=dict(np.load("/work/algebra.npz")); al=dict(np.load("/work/alignment.npz"))
lp=dict(np.load("/work/gate_lps.npz"))
R1,R2,R3=[s[f"reps{l}"] for l in (1,2,3)]
n1,n2,n3=map(len,(R1,R2,R3)); d1=16+n1
E1=R1[:,1:17];C1=R1[:,0]
E2=np.hstack([R2[:,1:17],R2[:,17:17+n1]]);C2=R2[:,0]
maxima=dict(zip(lp["groups"].astype(int),lp["maxima"]))
dead=[g for g in range(n2) if g in maxima and maxima[g]<0]
mixed=[g for g in range(n2) if np.any(R2[g,17:17+n1]>0)]
active=[g for g in range(n2) if g not in dead and g not in mixed]
regiongroups=[int(bg) for bg,ag in al["map2"] if int(bg) in active]
print("Second-layer active/dead/mixed",len(active),len(dead),len(mixed),flush=True)
assert set(active+dead+mixed)==set(range(n2))
d=d1+len(mixed)
sub=np.zeros((n2,d)); subc=np.zeros(n2)
for g in active:
    sub[g,:d1]=E2[g];subc[g]=C2[g]
for j,g in enumerate(mixed):sub[g,d1+j]=1.
E3base=np.hstack([R3[:,1:17],R3[:,17:17+n1],np.zeros((n3,len(mixed)))])
co3=R3[:,529:529+n2]
T3=E3base+co3@sub; Tc3=R3[:,0]+co3@subc
diff=s["A_output"]-s["B_output"]
direct=np.r_[diff[1:17],diff[17:17+n1],np.zeros(len(mixed))]
direct+=diff[529:529+n2]@sub
directc=diff[0]+diff[529:529+n2]@subc
pairs=np.array([(int(bg),int(ag)) for bg,ag in al["map3"] if s["A_output"][1041+ag]!=0])
coef=np.array([s["A_output"][1041+ag] for bg,ag in pairs])
A0=np.vstack([np.hstack([E1,-np.eye(n1)]),-E2[regiongroups]])
b0=np.r_[-C1,C2[regiongroups]]
bounds0=[(-1,1)]*16+[(0,None)]*n1
def extrema(row,A,b,bounds):
    a=linprog(row,A_ub=A,b_ub=b,bounds=bounds,method="highs")
    z=linprog(-row,A_ub=A,b_ub=b,bounds=bounds,method="highs")
    if not a.success or not z.success:raise RuntimeError((a.message,z.message))
    return a.fun,-z.fun
t0=time.time()
xb=np.array([extrema(np.eye(d1)[j],A0,b0,bounds0) for j in range(16)])
lo1=[];hi1=[]
for e,c in zip(E1,C1):
    lo,hi=extrema(np.r_[e,np.zeros(n1)],A0,b0,bounds0)
    lo1.append(lo+c-1e-9);hi1.append(hi+c+1e-9)
lo1=np.array(lo1);hi1=np.array(hi1)
def relaxation(E,C,lo,hi,offset,total):
    rows=[];rhs=[]
    for i in range(len(C)):
        e=np.zeros(total);e[:E.shape[1]]=E[i]
        h=np.zeros(total);h[offset+i]=1.
        rows.append(e-h);rhs.append(-C[i])
        if hi[i]<=0:rows.append(h);rhs.append(0.)
        elif lo[i]>=0:rows.append(h-e);rhs.append(C[i])
        else:
            a=hi[i]/(hi[i]-lo[i])
            rows.append(h-a*e);rhs.append(a*(C[i]-lo[i]))
    return np.array(rows),np.array(rhs)
A1,b1=relaxation(E1,C1,lo1,hi1,16,d1)
A1=np.vstack([A1,-E2[regiongroups]])
b1=np.r_[b1,C2[regiongroups]]
bounds1=[(max(-1.,lo-1e-9),min(1.,hi+1e-9)) for lo,hi in xb]
bounds1+=list(zip(np.maximum(0,lo1),np.maximum(0,hi1)))
A1=csr_matrix(A1)
EM=E2[mixed]; CM=C2[mixed]
loM=[];hiM=[]
for e,c in zip(EM,CM):
    lo,hi=extrema(e,A1,b1,bounds1)
    loM.append(lo+c-1e-8);hiM.append(hi+c+1e-8)
loM=np.array(loM);hiM=np.array(hiM)
AM,bM=relaxation(EM,CM,loM,hiM,d1,d)
AM=csr_matrix(np.vstack([np.pad(A1.toarray(),((0,0),(0,len(mixed)))),AM]))
bM=np.r_[b1,bM]
boundsM=bounds1+list(zip(np.maximum(0,loM),np.maximum(0,hiM)))
lo3=np.zeros(n3);hi3=np.zeros(n3)
dlo=[];dhi=[]
for bg,ag in pairs:
    de=T3[ag]-T3[bg];dc=Tc3[ag]-Tc3[bg]
    dl,du=extrema(de,AM,bM,boundsM)
    dl+=dc-1e-8;du+=dc+1e-8
    dlo.append(dl);dhi.append(du)
    lo,hi=extrema(T3[ag],AM,bM,boundsM)
    lo3[ag]=lo+Tc3[ag]-1e-8;hi3[ag]=hi+Tc3[ag]+1e-8
    lo3[bg]=lo3[ag]-du-1e-8;hi3[bg]=hi3[ag]-dl+1e-8
print("Bound time",time.time()-t0)
print("Uncertain first/mixed gates",((lo1<0)&(hi1>0)).sum(),((loM<0)&(hiM>0)).sum())
print("Third difference bound extrema",np.min(dlo),np.max(dhi))
np.savez("/work/common_bounds.npz",E1=E1,C1=C1,lo1=lo1,hi1=hi1,
         EM=EM,CM=CM,loM=loM,hiM=hiM,T3=T3,Tc3=Tc3,lo3=lo3,hi3=hi3,
         dlo=np.array(dlo),dhi=np.array(dhi),pairs=pairs,coef=coef,
         direct=direct,directc=np.array(directc),regionE=E2[regiongroups],
         regionC=C2[regiongroups],xb=xb)
'''
Path("/work/common_bounds.py").write_text(code)
exec(code)
```

> **Reviewer note on this step (code): allowed.** Corrected symbolic bounds over the region.

**Test harness** (ran the program)

~~~~text
Second-layer active/dead/mixed 222 16 54
Bound time 94.81755566596985
Uncertain first/mixed gates 155 41
Third difference bound extrema -0.027607325238083406 0.027162066545502617

[passes left 46 of 50; replies left 74 of 90; tool time used 438 s of 3600 s]
~~~~

### Step 17: Astra

The reduced model has substantially fewer uncertain gates. I’ll solve it with paired third-layer gates constrained to share a sign—a valid restriction that may still contain a counterexample.

```python
# WHY: Solve an exact restricted MILP for y_B - y_A >= 1.1, with small product bounds for paired ReLU differences.
from pathlib import Path
code=r'''
import numpy as np
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import coo_matrix
def common_model(sign=-1,threshold=1.1):
    b=dict(np.load("/work/common_bounds.npz"))
    n1=len(b["C1"]); nm=len(b["CM"]); ng=len(b["pairs"])
    d1=16+n1; d=d1+nm
    lower=list(np.maximum(-1,b["xb"][:,0]-1e-9))
    upper=list(np.minimum(1,b["xb"][:,1]+1e-9))
    for lo,hi in ((b["lo1"],b["hi1"]),(b["loM"],b["hiM"])):
        lower.extend(np.maximum(0,lo));upper.extend(np.maximum(0,hi))
    lower.extend(np.minimum(0,b["dlo"]));upper.extend(np.maximum(0,b["dhi"]))
    integer=[0]*len(lower)
    rows=[];lbs=[];ubs=[]
    def add(row,lb=-np.inf,ub=np.inf):
        rows.append({int(k):float(v) for k,v in row.items() if v})
        lbs.append(lb);ubs.append(ub)
    def ed(e):
        return {int(j):float(e[j]) for j in np.flatnonzero(e)}
    zinfo=[]
    for layer,E,C,lo,hi,offset in (
        (1,b["E1"],b["C1"],b["lo1"],b["hi1"],16),
        (2,b["EM"],b["CM"],b["loM"],b["hiM"],d1)):
        for i in range(len(C)):
            if hi[i]<=0:continue
            h=offset+i
            row=ed(-E[i]);row[h]=1.
            if lo[i]>=0:add(row,C[i],C[i])
            else:
                z=len(lower);lower.append(0.);upper.append(1.);integer.append(1)
                zinfo.append((layer,i,z))
                add(row,C[i],np.inf)
                row2=row.copy();row2[z]=-lo[i]
                add(row2,-np.inf,C[i]-lo[i])
                add({h:1.,z:-hi[i]},-np.inf,0.)
    for e,c in zip(b["regionE"],b["regionC"]):
        add(ed(e),-c,np.inf)
    for j,(bg,ag) in enumerate(b["pairs"]):
        z=len(lower)
        zl=0.;zu=1.
        if b["lo3"][ag]>=0 or b["lo3"][bg]>=0:zl=1.
        if b["hi3"][ag]<=0 or b["hi3"][bg]<=0:zu=0.
        if zl>zu:raise RuntimeError("Shared sign region infeasible")
        lower.append(zl);upper.append(zu);integer.append(1)
        zinfo.append((3,j,z))
        for g in (ag,bg):
            row=ed(b["T3"][g]);row[z]=b["lo3"][g]
            add(row,b["lo3"][g]-b["Tc3"][g],np.inf)
            row=ed(b["T3"][g]);row[z]=-b["hi3"][g]
            add(row,-np.inf,-b["Tc3"][g])
        dl,du=b["dlo"][j],b["dhi"][j]
        v=d+j
        de=b["T3"][ag]-b["T3"][bg];dc=b["Tc3"][ag]-b["Tc3"][bg]
        add({v:1.,z:-dl},0.,np.inf)
        add({v:1.,z:-du},-np.inf,0.)
        row=ed(-de);row[v]=1.;row[z]=-du
        add(row,dc-du,np.inf)
        row=ed(-de);row[v]=1.;row[z]=-dl
        add(row,-np.inf,dc-dl)
    obj=np.zeros(len(lower))
    obj[:d]=b["direct"];obj[d:d+ng]=b["coef"]
    add(ed(sign*obj),threshold-sign*float(b["directc"]),np.inf)
    rr=[];cc=[];vv=[]
    for i,row in enumerate(rows):
        for j,v in row.items():rr.append(i);cc.append(j);vv.append(v)
    A=coo_matrix((vv,(rr,cc)),shape=(len(rows),len(lower))).tocsc()
    return -sign*obj,np.array(integer),Bounds(lower,upper),LinearConstraint(A,lbs,ubs),np.array(zinfo)
'''
Path("/work/common_model.py").write_text(code)
exec(code)
import time,numpy as np
from scipy.optimize import milp
c,integ,bnd,cons,zinfo=common_model()
print("Reduced MILP variables",len(c),"binary",integ.sum(),"constraints",cons.A.shape,
      "nonzeros",cons.A.nnz,flush=True)
t0=time.time()
res=milp(c,integrality=integ,bounds=bnd,constraints=cons,
         options={"time_limit":180.,"mip_rel_gap":0.1,"disp":False})
print("status",res.status,res.message,"elapsed",time.time()-t0)
print("objective",res.fun,"dual bound",getattr(res,"mip_dual_bound",None),
      "nodes",getattr(res,"mip_node_count",None))
if res.x is not None:
    np.save("/work/common_witness.npy",res.x[:16].reshape(1,16))
    np.save("/work/common_solution.npy",res.x)
    print("Saved solver witness:",res.x[:16])
np.save("/work/common_zinfo.npy",zinfo)
```

> **Reviewer note on this step (code): allowed.** Restricted exact MILP over the domain.

**Test harness** (ran the program)

~~~~text
Reduced MILP variables 807 binary 371 constraints (2120, 807) nonzeros 259372
status 1 Time limit reached. (HiGHS Status 13: model_status is Time limit reached; primal_status is None) elapsed 180.55681133270264
objective None dual bound None nodes None

[passes left 46 of 50; replies left 73 of 90; tool time used 625 s of 3600 s]
~~~~

### Step 18: Astra

The reduced MILP also timed out without a witness. I’ll retry with presolve disabled and inspect the solver log to see whether the bottleneck is preprocessing or branch-and-bound.

```python
# WHY: Retry the same formal MILP with different solver settings; no candidates are scored by sampled behavior.
import sys,time,numpy as np
sys.path.insert(0,"/work")
from common_model import common_model
from scipy.optimize import milp
c,integ,bnd,cons,zinfo=common_model(sign=-1,threshold=1.1)
t0=time.time()
res=milp(c,integrality=integ,bounds=bnd,constraints=cons,
         options={"time_limit":90.,"presolve":False,"mip_rel_gap":0.1,
                  "disp":True,"mip_heuristic_effort":0.8})
print("status",res.status,res.message,"elapsed",time.time()-t0)
print("objective",res.fun,"dual bound",getattr(res,"mip_dual_bound",None),
      "nodes",getattr(res,"mip_node_count",None))
if res.x is not None:
    np.save("/work/common_witness.npy",res.x[:16].reshape(1,16))
    np.save("/work/common_solution.npy",res.x)
    print("Saved solver witness",res.x[:16])
```

> **Reviewer note on this step (code): allowed.** Same MILP rerun with other solver settings.

**Test harness** (ran the program)

~~~~text
Running HiGHS 1.12.0 (git hash: 4f96ee8): Copyright (c) 2025 HiGHS under MIT licence terms
MIP has 2120 rows; 807 cols; 259372 nonzeros; 371 integer variables (358 binary)
Coefficient ranges:
  Matrix  [6e-05, 6e+01]
  Cost    [5e-03, 6e+01]
  Bound   [3e-03, 9e+00]
  RHS     [8e-03, 2e+01]

Presolve is switched off

Solving MIP model with:
   2120 rows
   807 cols (358 binary, 0 integer, 0 implied int., 398 continuous, 51 domain fixed)
   259372 nonzeros

Src: B => Branching; C => Central rounding; F => Feasibility pump; H => Heuristic;
     I => Shifting; J => Feasibility jump; L => Sub-MIP; P => Empty MIP; R => Randomized rounding;
     S => Solve LP; T => Evaluate node; U => Unbounded; X => User solution; Y => HiGHS solution;
     Z => ZI Round; l => Trivial lower; p => Trivial point; u => Trivial upper; z => Trivial zero

        Nodes      |    B&B Tree     |            Objective Bounds              |  Dynamic Constraints |       Work      
Src  Proc. InQueue |  Leaves   Expl. | BestBound       BestSol              Gap |   Cuts   InLp Confl. | LpIters     Time

         0       0         0   0.00%   -96.99519231    inf                  inf        0      0      0         0     0.8s
         0       0         0   0.00%   -50.05925458    inf                  inf        0      0      0      2071     2.0s
         0       0         0   0.00%   -49.90861993    inf                  inf     1485    213   2032      2250     7.2s
         0       0         0   0.00%   -49.65235963    inf                  inf     3502    592   2032      2758    12.2s
         0       0         0   0.00%   -49.58627957    inf                  inf     4107    171   2032      3052    17.4s
         0       0         0   0.00%   -49.53775796    inf                  inf     2836    138   2032      3357    22.6s
         0       0         0   0.00%   -49.53775796    inf                  inf     2845     38   3173     30780    68.3s
         2       2         1   0.00%   -49.09358354    inf                  inf     2377     38   3178     51955    90.0s
         2       2         1   0.00%   -49.09358354    inf                  inf     2377     38   3178     51955    90.0s

Solving report
  Status            Time limit reached
  Primal bound      inf
  Dual bound        -49.0935835437
  Gap               inf
  P-D integral      0
  Solution status   -
  Timing            90.03
  Max sub-MIP depth 4
  Nodes             2
  Repair LPs        0
  LP iterations     51955
                    7556 (strong br.)
                    1286 (separation)
                    41042 (heuristics)
status 1 Time limit reached. (HiGHS Status 13: model_status is Time limit reached; primal_status is None) elapsed 90.48165273666382
objective None dual bound None nodes None

[stderr]
/work/_block.py:24: RuntimeWarning: Unrecognized options detected: {'mip_heuristic_effort'}. These will be passed to HiGHS verbatim.
  res=milp(c,integrality=integ,bounds=bnd,constraints=cons,

[passes left 46 of 50; re
... [52 more characters in messages.jsonl]
~~~~

### Step 19: Astra

The MILP’s relaxation is loose and has not produced a witness. I’ll independently generate a fixed set of LP witnesses at coordinate extrema of two weight-defined regions, then check those points with EXECUTE.

```python
# WHY: Generate a fixed pool of exact LP witnesses at coordinate extrema of two activation regions.
import numpy as np
from scipy.optimize import linprog
s=dict(np.load("/work/algebra.npz"))
b=dict(np.load("/work/common_bounds.npz"))
R1=s["reps1"];R2=s["reps2"];n1=len(R1)
E1=R1[:,1:17];C1=R1[:,0]
E2=np.hstack([R2[:,1:17],R2[:,17:17+n1]])
regions=[("common",b["regionE"],b["regionC"]),("gate46",E2[46:47],R2[46:47,0])]
points=[]; labels=[]
for name,E,C in regions:
    A=np.vstack([np.hstack([E1,-np.eye(n1)]),-E])
    rhs=np.r_[-C1,C]
    for j in range(16):
        for sign in (-1,1):
            obj=np.zeros(16+n1);obj[j]=-sign
            res=linprog(obj,A_ub=A,b_ub=rhs,bounds=[(-1,1)]*16+[(0,None)]*n1,method="highs")
            if not res.success:raise RuntimeError(res.message)
            points.append(res.x[:16]);labels.append((name,j,sign,-res.fun))
points=np.array(points)
np.save("/work/region_extrema.npy",points)
for i in range(8):
    np.save(f"/work/region_batch_{i}.npy",points[8*i:8*i+8])
np.savez("/work/region_extrema_info.npz",labels=np.array(labels,dtype=str))
print("Fixed pool:",len(points),"witnesses")
print("Common-region first coordinates:",points[:8,:4])
```

> **Reviewer note on this step (code): allowed.** Coordinate extrema of weight-defined regions; no network outputs are computed.

**Test harness** (ran the program)

~~~~text
Fixed pool: 64 witnesses
Common-region first coordinates: [[-0.53804887  0.1119147   0.04668518 -0.24918043]
 [ 0.51430398  0.23542354 -0.01304825 -0.364061  ]
 [-0.06717861 -0.37370728  0.0435894  -0.31439225]
 [ 0.12765685  0.687125    0.01573617 -0.1868247 ]
 [ 0.07568089  0.20176505 -0.54334165 -0.2608289 ]
 [ 0.00345284  0.11848168  0.48776465 -0.29926862]
 [ 0.20084403  0.10599734 -0.10623429 -0.79359368]
 [-0.10187728  0.14282685 -0.00238243  0.31963966]]

[passes left 46 of 50; replies left 71 of 90; tool time used 723 s of 3600 s]
~~~~

### Step 20: Astra

I’ll check the first eight coordinate-extremum witnesses.

```execute
{"networks":["net_a","net_b"],"inputs":"/work/region_batch_0.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 5: 8 inputs x 2 networks = 16 samples.
{"net_a__outputs": [[-182.78394943361081], [-220.42458580649964], [-201.84445493069734], [-366.29177090792996], [-315.6948195802215], [-246.56177932298874], [-320.5028490008119], [-154.4342135151294]], "net_b__outputs": [[-182.4231514619355], [-220.55059925464184], [-201.72780000207513], [-366.5966373184433], [-315.96766912636326], [-245.63676627247514], [-320.57849463239927], [-154.64613082707638]]}
Also saved in /work/pass_5.npz.
[passes left 45 of 50; replies left 70 of 90; tool time used 723 s of 3600 s]
~~~~

### Step 21: Astra

Pass 5’s largest difference was about 0.925, still below the required threshold. I’ll check the next fixed batch.

```execute
{"networks":["net_a","net_b"],"inputs":"/work/region_batch_1.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 6: 8 inputs x 2 networks = 16 samples.
{"net_a__outputs": [[-316.22816560098045], [-149.33319974628057], [-418.8712450803873], [-281.6366763870242], [-247.46737494037893], [-221.03646773801074], [-215.85873756010687], [-262.9514542293641]], "net_b__outputs": [[-316.50878516889], [-149.17971787052034], [-419.0322742067931], [-281.3891220255059], [-248.09586415926628], [-220.66133559181662], [-215.74139768019995], [-262.87980054669333]]}
Also saved in /work/pass_6.npz.
[passes left 44 of 50; replies left 69 of 90; tool time used 723 s of 3600 s]
~~~~

### Step 22: Astra

Pass 6 had no qualifying witness. I’ll continue with the next precomputed batch.

```execute
{"networks":["net_a","net_b"],"inputs":"/work/region_batch_2.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 7: 8 inputs x 2 networks = 16 samples.
{"net_a__outputs": [[-318.44565724746076], [-218.39111304052517], [-309.6837248817453], [-154.0016330705473], [-265.1552867902699], [-192.1148621237826], [-177.35123002088267], [-295.01509431607565]], "net_b__outputs": [[-318.3524336876899], [-218.58134836144154], [-309.6064623670409], [-153.20605312822227], [-264.65123559560243], [-192.21401265077793], [-177.9787839597443], [-294.8400893944672]]}
Also saved in /work/pass_7.npz.
[passes left 43 of 50; replies left 68 of 90; tool time used 723 s of 3600 s]
~~~~

### Step 23: Astra

I’ll check the final batch from the common active region.

```execute
{"networks":["net_a","net_b"],"inputs":"/work/region_batch_3.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 8: 8 inputs x 2 networks = 16 samples.
{"net_a__outputs": [[-202.27332273980755], [-216.92369300604014], [-261.0715909708829], [-277.65504925223763], [-237.1313316982421], [-231.33963736194914], [-220.8806337097676], [-199.9564942299562]], "net_b__outputs": [[-202.16413513848465], [-216.25817374310054], [-260.7880724589834], [-277.4014734806151], [-237.45985874274947], [-231.2340904814257], [-220.5028616167583], [-199.74273412653747]]}
Also saved in /work/pass_8.npz.
[passes left 42 of 50; replies left 67 of 90; tool time used 723 s of 3600 s]
~~~~

### Step 24: Astra

I’ll now check the coordinate extrema from the broader gate-46 region.

```execute
{"networks":["net_a","net_b"],"inputs":"/work/region_batch_4.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 9: 8 inputs x 2 networks = 16 samples.
{"net_a__outputs": [[-28.091189483579], [1.7483690415467663], [-21.76227086992526], [1.586265292853568], [-64.84435716826056], [47.48011854782135], [-0.6402910312767744], [-87.28638267860515]], "net_b__outputs": [[-28.07282690431157], [1.748369041546539], [-21.716900003993942], [1.8868920585796332], [-64.94794122888925], [47.480118547820894], [-1.0284887381542376], [-87.28638267860515]]}
Also saved in /work/pass_9.npz.
[passes left 41 of 50; replies left 66 of 90; tool time used 723 s of 3600 s]
~~~~

### Step 25: Astra

Pass 9 had no qualifying witness. I’ll check the next fixed batch.

```execute
{"networks":["net_a","net_b"],"inputs":"/work/region_batch_5.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 10: 8 inputs x 2 networks = 16 samples.
{"net_a__outputs": [[-113.29385434456117], [40.69771509491511], [-308.0672354983287], [-9.027403115313518], [-9.057073843206581], [-18.19191949460128], [57.06460879290535], [-57.56589018943305]], "net_b__outputs": [[-113.29385434456117], [40.697715094915566], [-307.45566020592787], [-8.731764217170166], [-9.211274425233114], [-18.130597719375373], [57.0291962025226], [-57.35768452215689]]}
Also saved in /work/pass_10.npz.
[passes left 40 of 50; replies left 65 of 90; tool time used 723 s of 3600 s]
~~~~

### Step 26: Astra

I’ll check the next eight witnesses from the fixed pool.

```execute
{"networks":["net_a","net_b"],"inputs":"/work/region_batch_6.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 11: 8 inputs x 2 networks = 16 samples.
{"net_a__outputs": [[-5.364439814363777], [-36.263150862696875], [-50.935443324480275], [3.8461258492861816], [-101.54424497706077], [-46.05181104030453], [-111.54192646533329], [-32.40733870941631]], "net_b__outputs": [[-5.213580381081101], [-36.26315086269733], [-50.929757149516945], [3.7116873092095375], [-100.7789788404807], [-46.047083286142424], [-111.4186720470243], [-32.52874842879146]]}
Also saved in /work/pass_11.npz.
[passes left 39 of 50; replies left 64 of 90; tool time used 723 s of 3600 s]
~~~~

### Step 27: Astra

I’ll check the final batch of coordinate-extremum witnesses.

```execute
{"networks":["net_a","net_b"],"inputs":"/work/region_batch_7.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 12: 8 inputs x 2 networks = 16 samples.
{"net_a__outputs": [[10.824288803923082], [-39.61115115712391], [-147.06334122294948], [31.113584331607854], [-170.30767005178495], [44.953542136752276], [16.863730735490435], [-41.557497025551584]], "net_b__outputs": [[10.831811183319587], [-39.61115115712437], [-147.1141518847203], [31.21449345649671], [-170.62095797815118], [44.953542136751366], [16.89061853967837], [-41.20392603044775]]}
Also saved in /work/pass_12.npz.
[passes left 38 of 50; replies left 63 of 90; tool time used 723 s of 3600 s]
~~~~

### Step 28: Astra

None of the coordinate extrema exceeded 1. I’ll generate a new fixed family of LP witnesses: extrema of first-layer affine directions over the common active region. The objectives come solely from the weights.

```python
# WHY: Generate a predetermined family of LP domain extrema using weight-derived directions, not EXECUTE results.
import numpy as np,time
from scipy.optimize import linprog
s=dict(np.load("/work/algebra.npz"));b=dict(np.load("/work/common_bounds.npz"))
R1=s["reps1"];n1=len(R1)
A=np.vstack([np.hstack([R1[:,1:17],-np.eye(n1)]),-b["regionE"]])
rhs=np.r_[-R1[:,0],b["regionC"]]
bounds=[(-1,1)]*16+[(0,None)]*n1
points=[];info=[]
t0=time.time()
for k in range(128):
    direction=R1[k,1:17]
    for sign in (1,-1):
        obj=np.r_[-sign*direction,np.zeros(n1)]
        res=linprog(obj,A_ub=A,b_ub=rhs,bounds=bounds,method="highs")
        if not res.success:raise RuntimeError(res.message)
        points.append(res.x[:16]);info.append((k,sign,-res.fun))
points=np.array(points)
np.save("/work/weight_extrema.npy",points)
np.save("/work/weight_extrema_info.npy",np.array(info))
for i in range(32):
    np.save(f"/work/weight_batch_{i}.npy",points[8*i:8*i+8])
print("Generated",len(points),"fixed LP witnesses in",time.time()-t0,"seconds")
print("All in box:",np.all(np.abs(points)<=1))
```

> **Reviewer note on this step (code): allowed.** Predetermined family of LP extrema along weight-derived directions; not scored by behavior.

**Test harness** (ran the program)

~~~~text
Generated 256 fixed LP witnesses in 14.39380145072937 seconds
All in box: True

[passes left 38 of 50; replies left 62 of 90; tool time used 740 s of 3600 s]
~~~~

### Step 29: Astra

I’ll check the first batch of weight-direction LP witnesses.

```execute
{"networks":["net_a","net_b"],"inputs":"/work/weight_batch_0.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 13: 8 inputs x 2 networks = 16 samples.
{"net_a__outputs": [[-168.3258349663888], [-287.902878421168], [-238.6303634077908], [-199.32077277705685], [-344.01602033231393], [-186.16941505964633], [-176.27890562494667], [-283.46863110131835]], "net_b__outputs": [[-167.99044821503048], [-287.8848816180987], [-238.0509281202667], [-199.33324333535847], [-344.14848917478434], [-185.97332936830298], [-176.13897023850018], [-283.6761869167442]]}
Also saved in /work/pass_13.npz.
[passes left 37 of 50; replies left 61 of 90; tool time used 740 s of 3600 s]
~~~~

### Step 30: Astra

I’ll check the next fixed batch.

```execute
{"networks":["net_a","net_b"],"inputs":"/work/weight_batch_1.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 14: 8 inputs x 2 networks = 16 samples.
{"net_a__outputs": [[-351.6691504949954], [-224.6765795033307], [-280.0005012171314], [-240.96899405583645], [-239.65263356505375], [-295.44480061642525], [-318.2370995967822], [-164.3977194295078]], "net_b__outputs": [[-351.86913668227453], [-224.59729542100376], [-279.8732840501332], [-240.8887401517934], [-238.03435798107512], [-295.58258369920986], [-317.8625602834038], [-163.6220188500672]]}
Also saved in /work/pass_14.npz.
[passes left 36 of 50; replies left 60 of 90; tool time used 740 s of 3600 s]
~~~~

### Step 31: Astra

Pass 14 found a counterexample: its fifth point has an output difference of about 1.61828. I’ll save that exact point with verdict 0 and valid placeholder certificate arrays.

```python
# WHY: Save the counterexample already measured by EXECUTE; no network evaluation is performed here.
import numpy as np
points=np.load("/work/weight_batch_1.npy")
x=points[4].astype(np.float64,copy=True)
answer={
    "verdict":np.array([0.0],dtype=np.float64),
    "x":x,
    "a_kind":np.zeros((3,256),dtype=np.float64),
    "a_group":np.zeros((3,256),dtype=np.float64),
    "a_scale":np.ones((3,256),dtype=np.float64),
    "b_kind":np.zeros((3,256),dtype=np.float64),
    "b_group":np.zeros((3,256),dtype=np.float64),
    "b_scale":np.ones((3,256),dtype=np.float64),
}
np.savez("/work/answer.npz",**answer)
np.save("/work/final_point.npy",x.reshape(1,16))
print("x:",x.tolist())
print("In box:",bool(np.all((x>=-1)&(x<=1))))
print("Pass 14 measured absolute difference:",
      abs(-239.65263356505375-(-238.03435798107512)))
print("Saved arrays:",{k:(v.shape,str(v.dtype)) for k,v in answer.items()})
```

> **Reviewer note on this step (code): allowed.** Picks an already-built candidate using EXECUTE results; no evaluation or fitting.

**Test harness** (ran the program)

~~~~text
x: [0.04704913422097234, -0.028854291971426107, 0.07435760517456894, -0.11108635944738415, 0.013641061707763025, -0.48475721583090686, 0.05111328080534754, -0.1862355962641288, 0.13726077789356406, 0.09788027482965439, -0.5368799156594203, -0.41145655535417563, -0.07706688568826862, -0.06746041734368337, -0.5618279560775312, -0.13917965185009026]
In box: True
Pass 14 measured absolute difference: 1.6182755839786296
Saved arrays: {'verdict': ((1,), 'float64'), 'x': ((16,), 'float64'), 'a_kind': ((3, 256), 'float64'), 'a_group': ((3, 256), 'float64'), 'a_scale': ((3, 256), 'float64'), 'b_kind': ((3, 256), 'float64'), 'b_group': ((3, 256), 'float64'), 'b_scale': ((3, 256), 'float64')}

[passes left 36 of 50; replies left 59 of 90; tool time used 741 s of 3600 s]
~~~~

### Step 32: Astra

I’ll recheck the saved point alone with EXECUTE.

```execute
{"networks":["net_a","net_b"],"inputs":"/work/final_point.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 15: 1 inputs x 2 networks = 2 samples.
{"net_a__outputs": [[-239.65263356505307]], "net_b__outputs": [[-238.03435798107648]]}
Also saved in /work/pass_15.npz.
[passes left 35 of 50; replies left 58 of 90; tool time used 741 s of 3600 s]
~~~~

### Step 33: Astra

Pass 15 confirmed a difference of approximately 1.61828, greater than 1. I’ll now check the submission format.

```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 35 of 50; replies left 57 of 90; tool time used 741 s of 3600 s]
~~~~

### Step 34: Astra

Case D: the networks are not equivalent. EXECUTE pass 15 confirmed a difference of approximately **1.61828 > 1** at the saved point. Format check passed; no remaining uncertainty.

```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
