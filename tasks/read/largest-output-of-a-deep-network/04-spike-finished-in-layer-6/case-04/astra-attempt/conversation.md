# Conversation: Find a network's largest output (spike finished in layer 6), case 04

| | |
|---|---|
| Task | [Find a network's largest output](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 8 |
| Test runs used | 1 of 50 |
| Thinking time | 7 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** Solver built exact rational symbolic expressions per unit, using ReLU(-z)=ReLU(z)-z and canonical hyperplane keys to merge units on the same hyperplane, plus interval bounds; then tightened with LP bounds carrying rational dual certificates to drop dead units, reducing to 42 relevant ReLUs. It solved a global MILP (big-M) over the box, getting max ≈12.70816 and a witness point. It then fixed the MILP's activation pattern, solved that region's LP, recovered the exact rational vertex (dyadic point) with a dual certificate (416421/32768), and submitted it after one EXECUTE confirmation.

**Rule check (followed the rules):** The solver used symbolic simplification, LP bounds and a global MILP over the full box, then an exact region LP certificate, and checked the result with one EXECUTE pass. No forward pass outside EXECUTE and no fitting occurred.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the weights’ structure first, then use symbolic or bounding analysis to find a global maximum.

```python
# WHY: Inspect the supplied weights without evaluating the network at any input.
import numpy as np
print(type(W))
print(list(W.keys()))
for k in range(1,8):
    a=np.asarray(W[f"W{k}"])
    b=np.asarray(W[f"b{k}"])
    print(f"Layer {k}: shape={a.shape}, nonzeros={np.count_nonzero(a)}, range=({a.min()}, {a.max()})")
    print("  row nonzeros:", np.count_nonzero(a,axis=1))
    print("  bias:", b)
    vals=np.unique(a)
    print("  weight values:", vals if len(vals)<100 else f"{len(vals)} unique: {vals[:15]} ... {vals[-15:]}")
```

> **Reviewer note on this step (code): allowed.** Only weight statistics are inspected; no input is evaluated.

**Test harness** (ran the program)

~~~~text
<class 'dict'>
['W1', 'b1', 'W2', 'b2', 'W3', 'b3', 'W4', 'b4', 'W5', 'b5', 'W6', 'b6', 'W7', 'b7']
Layer 1: shape=(64, 12), nonzeros=732, range=(-14.0, 13.5)
  row nonzeros: [10 12 11 12 12 12 12 12 11 10 11 12 10 12 10 10 12 11 10 11 12 12 12 11
 12 10 12 10 12 12 12 12 12 12 12 12 12 11 12 12 11 11 11 12 12 12 12 12
 12 12 11 12 11 12 12 11 12 12 11 10 10 12 10 12]
  bias: [ 7.32421875e-02  3.87695312e-01  2.03125000e-01 -1.18164062e-01
  3.19531250e+00 -1.66308594e+00  1.80312500e+01 -6.75390625e+00
 -3.63281250e-01 -1.32812500e-01  7.43164062e-01 -2.82031250e+00
  1.32812500e-01  6.39062500e+00  1.46484375e-01 -2.97460938e+00
 -3.60351562e-01 -2.81250000e-01 -5.43359375e+00  1.95312500e-03
  3.60351562e-01  4.92968750e+00  3.84765625e-01  7.03125000e-02
 -1.06640625e+00  2.71679688e+00 -9.02343750e-01  1.48730469e+00
 -4.50781250e+00  1.80468750e+00 -7.75390625e-01 -1.59765625e+00
  7.61718750e-01  1.90429688e-01  1.18164062e-01 -2.92187500e+00
 -1.41015625e+00 -1.40625000e-01  7.30468750e-01 -1.90429688e-01
  2.97265625e+00 -2.03125000e-01 -3.90625000e-03  5.26855469e+00
 -4.92968750e+00 -2.10742188e+01  1.80312500e+01  3.87695312e-01
  2.82031250e+00  6.65234375e+00 -1.48632812e+00  1.66308594e+00
  1.81640625e-01  1.06640625e+00  2.46484375e+00 -3.63281250e-01
 -7.69531250e-01 -1.44140625e+00 -9.76562500e-04 -7.32421875e-02
  2.71679688e+00 -6.75390625e+00 -3.32031250e-02  1.68847656e+00]
  weight values: 149 unique: [-14.   -13.   -11.75 -11.   -10.5   -9.75  -9.25  -9.    -8.75  -8.25
  -7.5   -7.25  -7.    -6.5   -6.25] ... [ 6.5    6.625  6.75   7.75   8.     8.125  8.25   8.375  8.75   9.
  9.25  10.25  10.5   11.75  13.5  ]
Layer 2: shape=(64, 64), nonzeros=2559, range=(-76.0, 72.0)
  row nonzeros: [13 44 53 45 37 61 38 43 48 53 40 44 41 48 52 42 41 42 42 41 47 43 17 44
 18 42 37 20 52 52 17 44 40 48 47 20 43 51 51 42 61 41 44 17 13  9 18 38
 42 53 41 41 42 51 37 12 47 48 41 61 45 41 48 25]
  bias: [  2.         -27.82421875 -61.27734375  46.66015625  11.64257812
 -76.44140625  -8.34667969  -7.1875     -86.41015625 122.5546875
  76.359375    51.859375    -5.74414062  21.60253906  -6.44335938
 -56.74609375 -26.75976562  28.37304688 -16.65429688  -4.79101562
 -83.24609375  14.375        1.          13.91210938   0.5
   8.85546875  -5.82128906   1.          12.88671875 -12.88671875
   2.          -6.95605469 -19.08984375  16.87402344  20.81152344
   1.         -14.375       68.52734375 -34.26367188  33.30859375
  76.44140625   2.87207031 -25.9296875    2.           1.
   1.           1.          33.38671875  -8.85546875 -61.27734375
   9.58203125  26.75976562  16.65429688 -17.13183594  11.64257812
   0.5        -20.81152344 -43.20507812 -11.48828125  38.22070312
 -23.33007812  -4.79101562 -67.49609375   2.        ]
  weight values: [-76.     -72.     -64.     -60.     -56.     -52.     -48.     -44.
 -40.     -36.     -34.     -32.     -30.     -28.     -26.     -24.
 -20.     -18.     -16.     -15.     -14.     -13.     -12.     -11.

... [8859 more characters in messages.jsonl]
~~~~

### Step 2: Astra

The repeated sign and scale patterns suggest algebraic cancellations. I’ll simplify them exactly using positive homogeneity and \(\operatorname{ReLU}(-z)=\operatorname{ReLU}(z)-z\), without evaluating any input.

```python
# WHY: Symbolically simplify the network using exact rational ReLU identities and global box bounds.
import numpy as np, pickle, math
from fractions import Fraction as F
from functools import reduce

bounds={i:(F(-1),F(1)) for i in range(12)}
nodes={}
cache={}
known_nonnegative=set()

def addto(out, e, scale=F(1)):
    for j,v in e.items():
        nv=out.get(j,F(0))+scale*v
        if nv: out[j]=nv
        elif j in out: del out[j]
    return out

def linear(row, prev, b):
    out={-1:F(float(b))} if b else {}
    for a,e in zip(row,prev):
        if a: addto(out,e,F(float(a)))
    return out

def interval(e):
    lo=hi=e.get(-1,F(0))
    for j,a in e.items():
        if j==-1: continue
        l,u=bounds[j]
        lo+=a*(l if a>0 else u)
        hi+=a*(u if a>0 else l)
    return lo,hi

def canonical(e):
    den=math.lcm(*(v.denominator for v in e.values()))
    nums={j:int(v*den) for j,v in e.items()}
    g=reduce(math.gcd,(abs(v) for v in nums.values()))
    first=min(j for j in nums if j!=-1) if any(j!=-1 for j in nums) else -1
    sign=1 if nums[first]>0 else -1
    key=tuple(sorted((j,v//(sign*g)) for j,v in nums.items()))
    return key,F(sign*g,den)

def relu(e):
    if not e: return {}
    key,scale=canonical(e)
    signedkey=(key,1 if scale>0 else -1)
    if signedkey in known_nonnegative:
        return e
    l,u=interval(e)
    if l>=0:
        out=e
    elif u<=0:
        out={}
    else:
        if key not in cache:
            j=12+len(nodes)
            ce={i:F(v) for i,v in key}
            cl,cu=interval(ce)
            nodes[j]=ce
            bounds[j]=(max(F(0),cl),max(F(0),cu))
            cache[key]=j
        j=cache[key]
        out={j:abs(scale)}
        if scale<0: addto(out,e)
    if out:
        k,s=canonical(out)
        known_nonnegative.add((k,1 if s>0 else -1))
    return out

layers=[]
prev=[{i:F(1)} for i in range(12)]
for k in range(1,7):
    before=len(nodes)
    pre=[linear(r,prev,b) for r,b in zip(W[f"W{k}"],W[f"b{k}"])]
    prev=[relu(e) for e in pre]
    layers.append(prev)
    print("Layer",k,": added nodes",len(nodes)-before,"total",len(nodes),
          "expression lengths",sorted(map(len,prev)))
output=linear(W["W7"][0],prev,W["b7"][0])
needed=set()
def visit(e):
    for j in e:
        if j>=12 and j not in needed:
            needed.add(j); visit(nodes[j])
visit(output)
print("OUTPUT:",output)
print("Needed nonlinear nodes:",len(needed), sorted(needed))
for j in sorted(needed):
    print("r"+str(j),"= ReLU(",nodes[j],")")
with open("/work/symbolic.pkl","wb") as f:
    pickle.dump(dict(nodes=nodes,bounds=bounds,layers=layers,output=output,needed=needed),f)
```

> **Reviewer note on this step (code): allowed.** This is an exact symbolic simplification using interval bounds over the full box [-1,1]^12, with no concrete input.

**Test harness** (ran the program)

~~~~text
Layer 1 : added nodes 24 total 24 expression lengths [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 12, 12, 12, 12, 12, 13, 13, 13, 13, 13, 13, 13, 13, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14]
Layer 2 : added nodes 31 total 55 expression lengths [0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 12, 12, 12, 13, 13, 13, 13, 13, 13, 13, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14]
Layer 3 : added nodes 34 total 89 expression lengths [0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 11, 12, 12, 12, 13, 13, 13, 13, 13, 13, 13, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14]
Layer 4 : added nodes 33 total 122 expression lengths [0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 11, 12, 12, 13, 13, 13, 13, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 15, 15, 16, 16, 17, 17, 22, 22]
Layer 5 : added nodes 37 total 159 expression lengths [0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 12, 12, 12, 12, 12, 13, 13, 13, 13, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 47, 52]
Layer 6 : added nodes 30 total 189 expression lengths [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 12, 13, 13, 13, 13, 13, 13, 13, 13, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 71]
OUTPUT: {-1: Fraction(-420862675, 32768), 171: Fraction(1, 16384), 140: Fraction(181, 4096), 145: Fraction(1, 16384), 104: Fraction(47, 512), 105: Fraction(33, 512), 74: Fraction(29, 1024), 75: Fraction(11, 64), 79: Fraction(31, 1024), 82: Fraction(155, 4096), 86: Fraction(145, 1024), 87: Fraction(39, 1024), 88: Fraction(47, 2048), 91: Fraction(73, 8192), 92: Fraction(127, 2048), 96: Fraction(9, 256), 36: Fraction(31, 512), 53: Fraction(47, 256), 54: Fraction(123, 2048), 56: Fraction(47, 2048), 57: Fraction(19, 64), 59: Fraction(143, 512), 61: Fraction(83, 2048), 62: Fraction(7, 1024), 63: Fraction(63, 2048), 65: Fraction(39, 512), 66: Fraction(25, 512), 98: Fraction(53, 4096), 121: Fraction(5, 128), 0: Fraction(-237017, 256), 1: Fraction(406051, 256), 2: Fraction(246249, 128), 3: Fraction(-190299, 512), 4: Fraction(355591, 256), 5: Fraction(-331641, 64), 6: Fraction(-1093873, 512), 8: Fraction(-164831, 256), 11: Fraction(-2016939, 512), 7: Fraction(-2448113, 512), 10: Fraction(-1341223, 256), 9: Fraction(-244179, 64), 80: Fraction(-5495, 1024), 124: Fraction(1, 64), 89: Fraction(-6, 1), 93: Fraction(439, 256), 125: Fraction(17, 1024), 130: Fraction(149, 4096), 132: Fraction(53, 4096), 133: Fraction(37, 2048), 149: Fraction(151, 8192), 152: Fraction(153, 2048), 154: Fraction(163, 4096), 159: Fraction(77, 4096), 161: Fraction(1, 16384)
... [17109 more characters in messages.jsonl]
~~~~

### Step 3: Astra

The first simplification leaves 106 relevant ReLUs. I’ll tighten their bounds over the whole box with LP relaxations, using rational dual certificates before eliminating any always-active or inactive unit.

```python
# WHY: Obtain globally valid LP bounds and simplify only ReLUs whose signs are certified over the box.
import numpy as np, pickle, math, time
from fractions import Fraction as F
from scipy.optimize import linprog

D=pickle.load(open("/work/symbolic.pkl","rb"))
orig=D["nodes"]; needed=sorted(D["needed"])
N=12+len(needed)
A=[]; B=[]; vb=[(F(-1),F(1)) for _ in range(12)]
mapping={i:{i:F(1)} for i in range(12)}
newnodes={}; sourceids={}; certificates=[]
def addto(out,e,s=F(1)):
    for j,a in e.items():
        z=out.get(j,F(0))+s*a
        if z: out[j]=z
        elif j in out: del out[j]
def rewrite(e):
    out={}
    for j,a in e.items():
        if j==-1: addto(out,{-1:a})
        else: addto(out,mapping[j],a)
    return out
def pow2scale(v):
    if v<=0:return F(1)
    ex=math.ceil(math.log2(float(v)))
    return F(2)**ex
def arr(e):
    z=np.zeros(len(vb))
    for j,a in e.items():
        if j>=0:z[j]=float(a)
    return z
def exact_lower(c,res,reconstruct=False):
    dual=[F(float(v)) if not reconstruct else F(float(v)).limit_denominator(1048576)
          for v in res.ineqlin.marginals]
    dual=[min(F(0),d) for d in dual]
    residual={j:a for j,a in c.items() if j>=0}
    val=c.get(-1,F(0))
    for d,row,b in zip(dual,A,B):
        if d:
            val+=d*b
            addto(residual,row,-d)
    for j,a in residual.items():
        val+=a*(vb[j][0] if a>0 else vb[j][1])
    return val
def lower_bound(e):
    mat=np.zeros((len(A),len(vb)))
    for ii,row in enumerate(A):
        for jj,a in row.items():mat[ii,jj]=float(a)
    res=linprog(arr(e), A_ub=mat if len(A) else None,
                b_ub=np.array([float(v) for v in B]) if B else None,
                bounds=[(float(l),float(u)) for l,u in vb],method="highs",
                options={"dual_feasibility_tolerance":1e-9,"primal_feasibility_tolerance":1e-9})
    if not res.success: raise RuntimeError(res.message)
    b1=exact_lower(e,res)
    if abs(float(b1))<1e-5:
        b1=max(b1,exact_lower(e,res,True))
    return b1, float(res.fun)+float(e.get(-1,0))
def outward(v,lower=True):
    q=2**36
    return F(math.floor(v*q) if lower else math.ceil(v*q),q)

start=time.time()
for old in needed:
    e=rewrite(orig[old])
    scale=pow2scale(max([abs(v) for v in e.values()]+[F(1)]))
    en={j:a/scale for j,a in e.items()}
    l,lpmin=lower_bound(en)
    ne={j:-a for j,a in en.items()}
    nl,negmax=lower_bound(ne)
    u=-nl
    if l>=0:
        mapping[old]=e
        status="active"
    elif u<=0:
        mapping[old]={}
        status="zero"
    else:
        l=outward(l,True);u=outward(u,False)
        j=len(vb)
        vb.append((F(0),u))
        mapping[old]={j:scale}
        newnodes[j]=en;sourceids[j]=old
        # en - r <= 0
        row={i:a for i,a in en.items() if i>=0}
        row[j]=row.get(j,F(0))-1
        A.append(row);B.append(-en.get(-1,F(0)))
        # (u-l)r - u*en <= -u*l, scaled by a power of two.
        sc=pow2scale(max(u-l,u,F(1)))
        row={i:-u*a/sc for i,a in en.items() if i>=0}
        row[j]=row.get(j,F(0))+(u-l)/sc
        A.append(row);B.append(u*(en.get(-1,F(0))-l)/sc)
        status=f"unstable q{j}"
    certificates.append((old,l,u,status))
    print(f"r{old}: [{float(l*scale):.8g}, {float(u*scale):.8g}] {status}")
output=rewrite(D["output"])
relevant=set()
def visit(e):
    for j in e:
        if j>=12 and j not in relevant:
            relevant.add(j);visit(newnodes[j])
visit(output)
print("Remaining nodes:",len(newnodes),"relevant:",len(relevant))
print("Output:",{j:float(a) for j,a in sorted(output.items())})
print("Elapsed:",time.time()-start)
pickle.dump(dict(nodes=newnodes,output=output,bounds=vb,A=A,B=B,
                 relevant=relevant,sourceids=sourceids,certificates=certificates),
            open("/work/lp_reduced.pkl","wb"))
```

> **Reviewer note on this step (code): allowed.** The LP relaxation bounds each ReLU over the whole box to certify stable units, which is symbolic analysis.

**Test harness** (ran the program)

~~~~text
r17: [-9561, 12967] unstable q12
r18: [-831, 1985] unstable q13
r19: [-9535, 12993] unstable q14
r23: [-4167, 4889] unstable q15
r28: [-13057, 13055] unstable q16
r29: [-3897, 5159] unstable q17
r32: [-6953, 7415] unstable q18
r34: [-3003, 2629] unstable q19
r35: [-12717, 23507] unstable q20
r36: [-257106.91, -14179] zero
r37: [-14661, 21563] unstable q21
r38: [-16551, 19673] unstable q22
r42: [-4373, 4971] unstable q23
r43: [-10599, 11545] unstable q24
r47: [-11595, 10549] unstable q25
r53: [-176076.36, -4202.5] zero
r54: [-616034.92, -15976] zero
r56: [-343934.78, -14194] zero
r57: [-24483.598, -870.1875] zero
r59: [-188035.08, -1467.875] zero
r60: [-1943, 1369] unstable q26
r61: [-215635.31, -11743] zero
r62: [-609965.18, -38192] zero
r63: [-282111, -13843] zero
r64: [-33676.784, 16] unstable q27
r65: [-116511, -1634] zero
r66: [-150285.6, -6961.5] zero
r73: [-14061, 16147] unstable q28
r74: [-1160127.3, -4468] zero
r75: [-88776, -3984] zero
r77: [-8163, 9949] unstable q29
r78: [-325807.42, 0] zero
r79: [-121503, -4468] zero
r80: [-3529, 2999] unstable q30
r82: [-359606.55, -55646.723] zero
r86: [-160653.45, 124.4783] unstable q31
r87: [-182727, -5172.6339] zero
r88: [-437731.21, -45366.278] zero
r89: [-757, 1019] unstable q32
r90: [-521, 687] unstable q33
r91: [-349493.1, -6972.1736] zero
r92: [-191618.21, -23192.487] zero
r93: [-96428.247, 32] unstable q34
r95: [-19333, 18043] unstable q35
r96: [-78692, 0] zero
r97: [-3237, 3867] unstable q36
r98: [-240012.27, -4482.0868] zero
r99: [-84151.295, -9379.9167] zero
r100: [-490227.7, -25436.073] zero
r101: [-334822.54, 256] unstable q37
r102: [-20373, 18539] unstable q38
r103: [33284.96, 880979.73] active
r104: [-420524.6, -9443.2614] zero
r105: [-428007.73, -11862.447] zero
r109: [-1164665.2, -40028.571] zero
r113: [-15579, 12069] unstable q39
r116: [23638.782, 827376.09] active
r117: [30009.667, 470925.59] active
r118: [-15789, 11731] unstable q40
r120: [-14375, 13145] unstable q41
r121: [13300.143, 177554.06] active
r123: [-7203, 5917] unstable q42
r124: [33269.296, 432082.68] active
r125: [-135331, 989.79866] unstable q43
r127: [-6909, 11587] unstable q44
r128: [-295701, 511.99629] unstable q45
r130: [-114213.03, 494.89561] unstable q46
r132: [29722.621, 260855] active
r133: [-410803.82, 0] zero
r136: [-3373, 3411] unstable q47
r137: [-14243, 11485] unstable q48
r140: [-1030963.2, -47071.161] zero
r142: [-4817, 4911] unstable q49
r143: [-3045, 3483] unstable q50
r145: [-274015.21, 0] zero
r148: [-2109, 2419] unstable q51
r149: [-2095305.2, -13150.201] zero
r152: [-46348, 255.99683] unstable q52
r153: [-3811, 3741] unstable q53
r154: [-317397.47, -29830.923] zero
r157: [-5039, 7633] unstable q54
r158: [-7915, 7189] unstable q55
r159: [-295337.17, -6558.0063] zero
r161: [-825186.7, 0] zero
r162: [-57225, -8164.9615] zero
r163: [-195837.54, 511.99366] unstable q56
r164: [-34761, 255.99683] unstable q57
r165: [-261600, -38368] zero
r166: [-424293.44, -39997.347] zero
r167: [-527018.35, -19796] ze
... [1164 more characters in messages.jsonl]
~~~~

### Step 4: Astra

The certified simplification reduces the output to an affine term plus 16 nonnegative terms, with 42 relevant ReLUs. I’ll formulate the remaining problem as a mixed-integer linear program over the full box.

```python
# WHY: Build and solve a global MILP encoding the remaining ReLUs exactly, not an input-scored search.
import numpy as np, pickle, math, time
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import csr_matrix

D=pickle.load(open("/work/lp_reduced.pkl","rb"))
rel=sorted(D["relevant"]); nodes=D["nodes"]
n=len(D["bounds"]); m=len(rel)
scales=np.ones(n+m)
for j in range(12,n):
    u=float(D["bounds"][j][1])
    scales[j]=2.0**math.ceil(math.log2(u)) if u>0 else 1
rows=[];lower=[];upper=[]
def add(row,lo=-np.inf,up=np.inf):
    v=np.zeros(n+m)
    for j,a in row.items():
        v[j]=float(a)*scales[j]
    rows.append(v);lower.append(lo);upper.append(up)
for row,b in zip(D["A"],D["B"]):
    add(row,up=float(b))
byold={old:(l,u) for old,l,u,s in D["certificates"]}
for t,j in enumerate(rel):
    e=nodes[j];l,u=map(float,byold[D["sourceids"][j]])
    z=n+t
    # q <= e - l(1-z)
    row={i:-float(a) for i,a in e.items() if i>=0}
    row[j]=row.get(j,0)+1
    row[z]=row.get(z,0)-l
    # Normalize by q's maximum scale to retain accuracy at narrow peaks.
    row={i:a/scales[j] for i,a in row.items()}
    add(row,up=(float(e.get(-1,0))-l)/scales[j])
    # q <= u*z
    add({j:1/scales[j],z:-u/scales[j]},up=0)
c=np.zeros(n+m)
for j,a in D["output"].items():
    if j>=0:c[j]=-float(a)*scales[j]
lb=np.array([float(l)/scales[j] for j,(l,u) in enumerate(D["bounds"])]+[0]*m)
ub=np.array([float(u)/scales[j] for j,(l,u) in enumerate(D["bounds"])]+[1]*m)
integrality=np.array([0]*n+[1]*m)
mat=csr_matrix(np.array(rows))
start=time.time()
res=milp(c,integrality=integrality,bounds=Bounds(lb,ub),
         constraints=LinearConstraint(mat,np.array(lower),np.array(upper)),
         options={"time_limit":180,"mip_rel_gap":1e-10,"presolve":True})
print(res.message)
print("MILP objective maximum:",None if res.fun is None else -res.fun+float(D["output"].get(-1,0)))
print("MILP upper bound:",None if getattr(res,"mip_dual_bound",None) is None else -res.mip_dual_bound+float(D["output"].get(-1,0)))
print("Gap:",getattr(res,"mip_gap",None),"Nodes:",getattr(res,"mip_node_count",None))
if res.x is not None: print("Witness:",res.x[:12])
print("Elapsed:",time.time()-start)
pickle.dump(dict(result=res,scales=scales,c=c,lb=lb,ub=ub,integrality=integrality,
                 matrix=mat,lower=np.array(lower),upper=np.array(upper),rel=rel),
            open("/work/milp.pkl","wb"))
```

> **Reviewer note on this step (code): allowed.** A global MILP encoding of the network over the box returns the optimum and a witness.

**Test harness** (ran the program)

~~~~text
Optimization terminated successfully. (HiGHS Status 7: Optimal)
MILP objective maximum: 12.708160420860366
MILP upper bound: 12.708160420860366
Gap: 0.0 Nodes: 1702
Witness: [ 0.06249994 -0.59375011 -0.35937507  0.17187513 -0.20312499 -0.64062494
  0.14062468  0.73437489  0.43749965 -0.06250034 -0.81249969  0.48437522]
Elapsed: 15.955030918121338

[passes left 50 of 50; replies left 86 of 90; tool time used 21 s of 3600 s]
~~~~

### Step 5: Astra

The global MILP reports a maximum of about \(12.70816042\), at a point close to simple dyadic coordinates. I’ll refine its optimal activation region with an exact rational LP certificate.

```python
# WHY: Refine the MILP's optimal region by LP and certify its optimum with exact rational primal/dual arithmetic.
import pickle, numpy as np, sympy as sp
from fractions import Fraction as F
from scipy.optimize import linprog

D=pickle.load(open("/work/lp_reduced.pkl","rb"))
M=pickle.load(open("/work/milp.pkl","rb"))
n=len(D["bounds"])
pattern={j:int(round(M["result"].x[n+t])) for t,j in enumerate(M["rel"])}
aff={i:{i:F(1)} for i in range(12)}
def addto(out,e,s=F(1)):
    for j,a in e.items():
        v=out.get(j,F(0))+s*a
        if v:out[j]=v
        elif j in out:del out[j]
def expand(e):
    out={}
    for j,a in e.items():
        if j==-1:addto(out,{-1:a})
        else:addto(out,aff[j],a)
    return out
Ar=[];br=[];labels=[]
for j in M["rel"]:
    e=expand(D["nodes"][j])
    sign=-1 if pattern[j] else 1
    row=[sign*e.get(i,F(0)) for i in range(12)]
    b=-sign*e.get(-1,F(0))
    if any(row):
        scale=max(abs(v) for v in row)
        Ar.append([v/scale for v in row]);br.append(b/scale);labels.append(("relu",j))
    else:
        assert b>=0,("infeasible branch",j,b)
    aff[j]=e if pattern[j] else {}
out=expand(D["output"])
for i in range(12):
    for sign in [-1,1]:
        row=[F(0)]*12;row[i]=F(sign)
        Ar.append(row);br.append(F(1));labels.append(("box",i,sign))
c=[out.get(i,F(0)) for i in range(12)]
res=linprog(-np.array(list(map(float,c))),A_ub=np.array(Ar,dtype=float),
            b_ub=np.array(br,dtype=float),bounds=[(None,None)]*12,method="highs",
            options={"primal_feasibility_tolerance":1e-10,"dual_feasibility_tolerance":1e-10})
assert res.success,res.message
print("Region LP witness:",res.x)
print("Region LP maximum:",-res.fun+float(out.get(-1,0)))
# Recover an exact LP vertex from active linear constraints.
slacks=np.array(br,dtype=float)-np.array(Ar,dtype=float)@res.x
selected=[];rank=0
for t in np.argsort(abs(slacks)):
    if abs(slacks[t])>1e-7:break
    mat=sp.Matrix([Ar[k] for k in selected+[int(t)]])
    rk=mat.rank()
    if rk>rank:selected.append(int(t));rank=rk
    if rank==12:break
assert rank==12,rank
X=sp.Matrix([Ar[k] for k in selected]).inv()*sp.Matrix([br[k] for k in selected])
x=[F(int(a.p),int(a.q)) for a in X]
violations=[(k,sum(a*v for a,v in zip(row,x))-b)
            for k,(row,b) in enumerate(zip(Ar,br)) if sum(a*v for a,v in zip(row,x))>b]
assert not violations,violations
maximum=out.get(-1,F(0))+sum(a*v for a,v in zip(c,x))
# Exact upper certificate for the entire chosen activation region.
support=[i for i,d in enumerate(res.ineqlin.marginals) if d < -1e-8]
S=sp.Matrix([Ar[i] for i in support])
lam=S.T.gauss_jordan_solve(sp.Matrix(c))[0]
assert all(v>=0 for v in lam),lam
assert S.T*lam==sp.Matrix(c)
dual_value=sp.Rational(out.get(-1,F(0)))+sum(lam[t]*sp.Rational(br[i]) for t,i in enumerate(support))
assert dual_value==sp.Rational(maximum),(dual_value,maximum)
print("Exact maximiser:",[str(v) for v in x])
print("Exact region maximum:",maximum,"=",float(maximum))
print("Exact primal feasibility and region dual optimality: verified")
print("Global MILP bound minus exact region optimum:",
      -M["result"].mip_dual_bound+float(D["output"].get(-1,0))-float(maximum))
np.save("/work/maximiser.npy",np.array([list(map(float,x))],dtype=np.float64))
np.savez("/work/answer.npz",maximiser=np.array(list(map(float,x)),dtype=np.float64),
         maximum=np.array([float(maximum)],dtype=np.float64))
pickle.dump(dict(x=x,maximum=maximum,pattern=pattern,A=Ar,b=br,c=c,
                 constant=out.get(-1,F(0)),dual_support=support,dual=lam),
            open("/work/region_certificate.pkl","wb"))
```

> **Reviewer note on this step (code): allowed.** An exact LP over the MILP's optimal activation region (not a box around a chosen point) gives the optimum value and witness with a dual certificate.

**Test harness** (ran the program)

~~~~text
Region LP witness: [ 0.0625   -0.59375  -0.359375  0.171875 -0.203125 -0.640625  0.140625
  0.734375  0.4375   -0.0625   -0.8125    0.484375]
Region LP maximum: 12.708160400392444
Exact maximiser: ['1/16', '-19/32', '-23/64', '11/64', '-13/64', '-41/64', '9/64', '47/64', '7/16', '-1/16', '-13/16', '31/64']
Exact region maximum: 416421/32768 = 12.708160400390625
Exact primal feasibility and region dual optimality: verified
Global MILP bound minus exact region optimum: 2.0469741457418422e-08

[passes left 50 of 50; replies left 85 of 90; tool time used 23 s of 3600 s]
~~~~

### Step 6: Astra

The exact LP optimum is \(416421/32768=12.708160400390625\), within \(2.1\times10^{-8}\) of the global MILP bound. I’ll now check the original network at its rational maximiser using EXECUTE.

```execute
{"networks":["source"],"inputs":"/work/maximiser.npy","return":["outputs"]}
```

> **Reviewer note on this step (code): allowed.** The network output is obtained only through the metered EXECUTE action.

**Test harness** (test run)

~~~~text
Pass 1: 1 inputs x 1 networks = 1 samples.
{"source__outputs": [[12.708160400390625]]}
Also saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 84 of 90; tool time used 23 s of 3600 s]
~~~~

### Step 7: Astra

EXECUTE Pass 1 returned exactly \(12.708160400390625\) at the certified maximiser. I’ll check the submission format now.

```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 49 of 50; replies left 83 of 90; tool time used 23 s of 3600 s]
~~~~

### Step 8: Astra

Maximum: **12.708160400390625**

Maximiser:
\[
(1/16,-19/32,-23/64,11/64,-13/64,-41/64,9/64,47/64,7/16,-1/16,-13/16,31/64).
\]

Pass 1 returned this maximum exactly; CHECK passed. The exact regional LP certificate agrees with the numerical global MILP bound within \(2.1\times10^{-8}\).

```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
