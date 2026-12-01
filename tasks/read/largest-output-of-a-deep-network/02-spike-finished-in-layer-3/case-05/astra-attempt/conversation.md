# Conversation: Find a network's largest output (spike finished in layer 3), case 05

| | |
|---|---|
| Task | [Find a network's largest output](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 10 |
| Test runs used | 1 of 50 |
| Thinking time | 8 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver propagated exact rational affine expressions of x layer by layer, merging rows that share one hyperplane and applying relu(t)-relu(-t)=t, so only 23 relevant ReLU symbols remained. LP bounds plus a MILP (bugged first, then corrected) located the region. It then rewrote the output as a max of three concave branches (base, outer tent, outer+inner tent), solved each by LP, rebuilt the winning branch's 12x12 vertex exactly with sympy (rational primal x and dual), proved the four other output terms are always inactive with rational dual bounds, and submitted M=633995/16384 at that point.

**Rule check (followed the rules):** The solver used symbolic reduction, domain-wide LP/MILP and exact rational certificates, and checked the point with one EXECUTE pass. No forward pass outside EXECUTE and no fitting.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the weights for structure, then use domain-wide analysis or optimization to find a certified maximizer.
```python
# WHY: Inspect the supplied weights and biases without evaluating the network at any input.
import numpy as np
print(type(W))
print(list(W.keys()))
for k in range(1,8):
    a=np.asarray(W[f"W{k}"]); b=np.asarray(W[f"b{k}"])
    print("layer",k,"shape",a.shape,"nonzeros",np.count_nonzero(a),
          "range",(a.min(),a.max()),"bias range",(b.min(),b.max()))
    print("row nonzeros",np.count_nonzero(a,axis=1))
    print("bias",b)
np.savez("/work/source_weights.npz",**{key:np.asarray(W[key]) for key in W})
```


I’ll inspect the weights for structure without evaluating the network.
```python
# WHY: Inspect weights and biases to plan domain-wide analysis; no input is evaluated.
import numpy as np
print(type(W))
print(list(W.keys()))
for k in range(1,8):
    a=np.asarray(W[f"W{k}"]); b=np.asarray(W[f"b{k}"])
    print("layer",k,"shape",a.shape,"nonzeros",np.count_nonzero(a),
          "range",(a.min(),a.max()),"bias range",(b.min(),b.max()))
    print("row nonzeros",np.count_nonzero(a,axis=1))
    print("bias",b)
np.savez("/work/source_weights.npz",**{key:np.asarray(W[key]) for key in W})
```

> **Reviewer note on this step (code): allowed.** Weight inspection only; nothing was executed.

**Test harness** (reply not understood)

~~~~text
A reply may hold at most one action block; this one holds 2. Nothing was run.
[passes left 50 of 50; replies left 89 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 2: Astra

I’ll inspect the weights without evaluating the network.
```python
# WHY: Inspect weights and biases to plan domain-wide analysis; no input is evaluated.
import numpy as np
print(type(W))
print(list(W.keys()))
for k in range(1,8):
    a=np.asarray(W[f"W{k}"]); b=np.asarray(W[f"b{k}"])
    print("layer",k,"shape",a.shape,"nonzeros",np.count_nonzero(a),
          "range",(a.min(),a.max()),"bias range",(b.min(),b.max()))
    print("row nonzeros",np.count_nonzero(a,axis=1))
    print("bias",b)
np.savez("/work/source_weights.npz",**{key:np.asarray(W[key]) for key in W})
```

> **Reviewer note on this step (code): allowed.** Statistics of weights; no input evaluated.

**Test harness** (ran the program)

~~~~text
<class 'dict'>
['W1', 'b1', 'W2', 'b2', 'W3', 'b3', 'W4', 'b4', 'W5', 'b5', 'W6', 'b6', 'W7', 'b7']
layer 1 shape (64, 12) nonzeros 739 range (np.float64(-13.75), np.float64(12.25)) bias range (np.float64(-18.43359375), np.float64(8.216796875))
row nonzeros [12 12 12 11 10 12 12 12 10 11 11 11 12 12 12 12 12 11 12 12 12 11 12 12
 12 12 12 10 11 10 11 12 11 12 11 12 11 10 11 12 12 12 10 11 12 12 11 12
 12 11 12 12 12 12 12 11 12 11 12 12 12 12 12 12]
bias [-1.88281250e+00  1.07421875e+00  7.90039062e-01  1.48437500e+00
 -2.92968750e-02  3.02343750e+00  4.10839844e+00  5.17578125e-01
  3.49609375e+00  1.36718750e-02  2.38671875e+00 -6.83593750e-03
 -6.03125000e+00  2.85156250e+00 -3.46875000e+00  1.88281250e+00
  6.03125000e+00  3.92578125e+00  3.16406250e-01  2.80273438e-01
 -1.07421875e+00 -1.74218750e+00 -7.12890625e-01 -1.51171875e+00
 -3.16015625e+00 -2.75781250e+00  1.58007812e+00 -1.74804688e+00
 -1.74218750e+00 -1.74804688e+00  1.01562500e-01 -6.32812500e-01
  5.07812500e-02 -5.60546875e-01 -1.96289062e+00 -5.17578125e-01
 -7.42187500e-01 -1.17187500e-01 -1.96289062e+00  1.07421875e+00
 -1.03515625e+00  1.37890625e+00  5.85937500e-02  1.48437500e+00
 -1.84335938e+01 -3.01562500e+00 -4.77343750e+00 -2.80273438e-01
  4.73632812e-01 -5.07812500e-02  8.21679688e+00 -9.41406250e-01
 -4.73632812e-01 -4.10839844e+00  1.26562500e+00  1.74218750e+00
  1.37890625e+00  2.38671875e+00  1.73437500e+00 -8.67187500e-01
 -7.55859375e-01  4.60839844e+00  4.73632812e-01 -2.85156250e+00]
layer 2 shape (64, 64) nonzeros 2886 range (np.float64(-576.0), np.float64(60.0)) bias range (np.float64(-91.70703125), np.float64(140.5078125))
row nonzeros [24 55 47 54 47 45 44 52 33 47 55 51 55 45 33 40 49 48 35 40 35 49 43 49
 47 51 44 46 40 47 49 49 43 41 46 46 45 17 41 54 49 45 44 45 45 46 48 43
 51 52 40 54 45 35 45 40 46 46 48 49 49 44 52 44]
bias [  4.           3.6484375  -41.15625     -9.35644531  20.578125
  55.0625     -70.25390625  19.54980469  17.00390625  20.578125
  -3.6484375  -91.70703125   3.6484375   -2.95507812  -8.50195312
   1.20410156 -16.34375     -5.04101562   3.57421875  -1.20410156
  -1.78710938  -7.05664062  56.06640625  68.71875     23.11523438
  22.92675781 140.5078125  -24.69628906  -7.57421875 -11.55761719
  28.2265625  -68.71875     28.03320312  -8.23925781  24.69628906
 -65.8828125   11.8203125    2.           8.23925781  18.71289062
  16.34375    -37.953125   -29.8046875   75.90625     13.765625
  16.47070312  10.08203125 -56.06640625  22.92675781 -19.54980469
   3.78710938 -18.71289062 -13.765625     0.89355469  75.90625
  -1.20410156  49.39257812  65.8828125    5.04101562 -65.375
 -68.71875      7.45117188  19.54980469 -29.8046875 ]
layer 3 shape (64, 64) nonzeros 2674 range (np.float64(-96.0), np.float64(44.0)) bias range (np.float64(-109.1875), np.float64(83.36328125))
row nonzeros [42 39 48 46 47 40 45 52 44 45 47 39 39 45 27 44 48 51 47 39 51 27 51 45
 18 54 42 44 40 42 27 39 46 47 54 35 45 46 44 47 39 52 17 51 51 44  1 40
 20 45 39
... [5027 more characters in messages.jsonl]
~~~~

### Step 3: Astra

Many rows appear to be scaled copies or opposites. I’ll simplify these identities symbolically, including \(\operatorname{ReLU}(t)-\operatorname{ReLU}(-t)=t\), to isolate the part that affects the output.
```python
# WHY: Derive a global symbolic representation from weights using exact ReLU identities,
# without computing activations or outputs at any particular input.
import numpy as np, pickle
from fractions import Fraction as F

D=np.load("/work/source_weights.npz")
# Keys -1, 0..11, and >=12 denote constant, inputs, and canonical ReLU symbols.
def add_scaled(dst, src, c):
    if not c: return
    for j,v in src.items():
        t=dst.get(j,F(0))+c*v
        if t: dst[j]=t
        elif j in dst: del dst[j]
def scaled(src,c):
    return {j:c*v for j,v in src.items() if c*v}
defs={}
cache={}
layers=[]
h=[{i:F(1)} for i in range(12)]
nextid=12
def canonical(p):
    # Prefer a variable rather than the constant for orientation.
    keys=sorted(p,key=lambda j:(j==-1,j))
    fac=p[keys[0]]
    q={j:v/fac for j,v in p.items()}
    return tuple(sorted(q.items())),q,fac
for k in range(1,7):
    mat=D[f"W{k}"]; bias=D[f"b{k}"]
    out=[]
    for r in range(64):
        p={-1:F(float(bias[r]))} if bias[r] else {}
        for j in np.flatnonzero(mat[r]):
            add_scaled(p,h[j],F(float(mat[r,j])))
        # Constants and nonnegative combinations of ReLU symbols need no new ReLU.
        if not p:
            z={}
        elif all((j==-1 or j>=12) and v>=0 for j,v in p.items()):
            z=p.copy()
        elif all((j==-1 or j>=12) and v<=0 for j,v in p.items()):
            z={}
        else:
            key,q,fac=canonical(p)
            if key not in cache:
                cache[key]=nextid
                defs[nextid]={"affine":q,"layer":k,"unit":r}
                nextid+=1
            rid=cache[key]
            if fac>0:
                z={rid:fac}
            else:
                z={rid:-fac}
                add_scaled(z,p,F(1))
        out.append(z)
    h=out; layers.append(h)
    print("Layer",k,"total symbolic ReLUs",len(defs),
          "max expression length",max(map(len,h)))
y={-1:F(float(D["b7"][0]))} if D["b7"][0] else {}
for j in np.flatnonzero(D["W7"][0]):
    add_scaled(y,h[j],F(float(D["W7"][0,j])))
needed=set(j for j in y if j>=12)
todo=list(needed)
while todo:
    j=todo.pop()
    for i in defs[j]["affine"]:
        if i>=12 and i not in needed:
            needed.add(i);todo.append(i)
print("Output symbolic expression:",y)
print("Number of relevant ReLUs:",len(needed))
for j in sorted(needed):
    print("R",j,"=",defs[j])
with open("/work/symbolic.pkl","wb") as f:
    pickle.dump({"defs":defs,"layers":layers,"output":y,"needed":needed},f)
```

> **Reviewer note on this step (code): allowed.** Exact symbolic reduction of the ReLU graph from weights, at no specific input.

**Test harness** (ran the program)

~~~~text
Layer 1 total symbolic ReLUs 22 max expression length 14
Layer 2 total symbolic ReLUs 47 max expression length 14
Layer 3 total symbolic ReLUs 71 max expression length 14
Layer 4 total symbolic ReLUs 93 max expression length 14
Layer 5 total symbolic ReLUs 114 max expression length 14
Layer 6 total symbolic ReLUs 135 max expression length 14
Output symbolic expression: {-1: Fraction(59427, 32768), 2: Fraction(1151, 512), 6: Fraction(-29, 32), 8: Fraction(-533, 512), 5: Fraction(-359, 256), 4: Fraction(97, 64), 10: Fraction(-1203, 512), 9: Fraction(853, 512), 11: Fraction(19, 32), 0: Fraction(-155, 256), 3: Fraction(-205, 128), 7: Fraction(199, 256), 1: Fraction(-421, 256), 76: Fraction(42559, 4), 80: Fraction(43055, 16), 56: Fraction(25637, 4), 81: Fraction(17385, 16), 82: Fraction(8321, 8)}
Number of relevant ReLUs: 23
R 12 = {'affine': {-1: Fraction(-241, 480), 0: Fraction(1, 1), 1: Fraction(-3, 10), 2: Fraction(11, 10), 3: Fraction(-7, 10), 4: Fraction(29, 30), 5: Fraction(-19, 15), 6: Fraction(-11, 15), 7: Fraction(-1, 6), 8: Fraction(16, 15), 9: Fraction(3, 5), 10: Fraction(-19, 30), 11: Fraction(-11, 30)}, 'layer': 1, 'unit': 0}
R 14 = {'affine': {-1: Fraction(809, 192), 0: Fraction(1, 1), 1: Fraction(-23, 3), 2: Fraction(2, 3), 3: Fraction(-34, 3), 4: Fraction(5, 1), 5: Fraction(-22, 3), 6: Fraction(-2, 3), 7: Fraction(-22, 3), 8: Fraction(4, 1), 9: Fraction(9, 1), 10: Fraction(20, 3), 11: Fraction(17, 3)}, 'layer': 1, 'unit': 2}
R 18 = {'affine': {-1: Fraction(4207, 640), 0: Fraction(1, 1), 1: Fraction(12, 5), 2: Fraction(13, 10), 3: Fraction(19, 10), 4: Fraction(-23, 10), 5: Fraction(22, 5), 6: Fraction(1, 10), 7: Fraction(-17, 10), 8: Fraction(-17, 5), 9: Fraction(-43, 10), 10: Fraction(1, 1), 11: Fraction(-1, 2)}, 'layer': 1, 'unit': 6}
R 19 = {'affine': {-1: Fraction(-53, 384), 0: Fraction(1, 1), 1: Fraction(-3, 10), 2: Fraction(11, 10), 3: Fraction(-7, 10), 4: Fraction(29, 30), 5: Fraction(-19, 15), 6: Fraction(-11, 15), 7: Fraction(-1, 6), 8: Fraction(16, 15), 9: Fraction(3, 5), 10: Fraction(-19, 30), 11: Fraction(-11, 30)}, 'layer': 1, 'unit': 7}
R 22 = {'affine': {-1: Fraction(-611, 160), 0: Fraction(1, 1), 1: Fraction(-6, 5), 2: Fraction(-3, 10), 3: Fraction(1, 5), 4: Fraction(9, 10), 5: Fraction(17, 5), 6: Fraction(-2, 1), 7: Fraction(39, 10), 8: Fraction(1, 1), 9: Fraction(11, 10), 10: Fraction(-1, 5)}, 'layer': 1, 'unit': 10}
R 23 = {'affine': {-1: Fraction(-193, 56), 0: Fraction(1, 1), 1: Fraction(6, 7), 2: Fraction(-7, 1), 3: Fraction(-12, 7), 4: Fraction(-26, 7), 5: Fraction(39, 7), 6: Fraction(4, 7), 7: Fraction(9, 7), 8: Fraction(3, 7), 9: Fraction(1, 7), 10: Fraction(19, 7), 11: Fraction(20, 7)}, 'layer': 1, 'unit': 12}
R 24 = {'affine': {-1: Fraction(-365, 224), 0: Fraction(1, 1), 1: Fraction(6, 7), 2: Fraction(-7, 1), 3: Fraction(-12, 7), 4: Fraction(-26, 7), 5: Fraction(39, 7), 6: Fraction(4, 7), 7: Fraction(9, 7), 8: Fraction(3, 7), 9: Fraction(1, 7), 10: Fraction(19, 7), 11: Fraction(20, 7)}, 'layer': 1, 'unit': 13}
... [5943 more characters in messages.jsonl]
~~~~

### Step 4: Astra

The symbolic reduction leaves only 23 relevant ReLUs. I’ll bound them over the full box, then solve the resulting mixed-integer linear program.
```python
# WHY: Bound and globally optimize the exact reduced ReLU graph over the entire box
# using LP relaxations and a MILP; no network is evaluated at a chosen input.
import numpy as np, pickle, time
from scipy.optimize import linprog, milp, Bounds, LinearConstraint
from scipy.sparse import csr_matrix

S=pickle.load(open("/work/symbolic.pkl","rb"))
ids=sorted(S["needed"]); m=len(ids); n=12+m
pos={j:12+i for i,j in enumerate(ids)}
P=np.zeros((m,n)); b=np.zeros(m)
for i,j in enumerate(ids):
    for k,v in S["defs"][j]["affine"].items():
        if k==-1: b[i]=float(v)
        else: P[i,k if k<12 else pos[k]]=float(v)
obj=np.zeros(n); const=0.
for k,v in S["output"].items():
    if k==-1: const=float(v)
    else: obj[k if k<12 else pos[k]]=float(v)

# Sequential domain-wide LP bounds, using the ReLU convex hulls of earlier nodes.
L=[]; U=[]
A=[]; rhs=[]
vl=np.r_[-np.ones(12),np.zeros(m)]
vu=np.r_[np.ones(12),np.full(m,np.inf)]
for i,j in enumerate(ids):
    bounds=list(zip(vl,vu))
    mn=linprog(P[i],A_ub=np.asarray(A) if A else None,
               b_ub=np.asarray(rhs) if A else None,bounds=bounds,method="highs")
    mx=linprog(-P[i],A_ub=np.asarray(A) if A else None,
               b_ub=np.asarray(rhs) if A else None,bounds=bounds,method="highs")
    assert mn.success and mx.success,(mn.message,mx.message)
    lo=mn.fun+b[i]; hi=-mx.fun+b[i]
    pad=1e-9*max(1,abs(lo),abs(hi))
    lo-=pad;hi+=pad
    L.append(lo);U.append(hi);vu[12+i]=max(0,hi)
    # h >= p
    row=P[i].copy(); row[12+i]-=1
    A.append(row);rhs.append(-b[i])
    if hi<=0:
        vu[12+i]=0
    elif lo>=0:
        row=-P[i].copy();row[12+i]+=1
        A.append(row);rhs.append(b[i])
    else:
        slope=hi/(hi-lo)
        row=-slope*P[i]; row[12+i]+=1
        A.append(row);rhs.append(slope*(b[i]-lo))
    print("symbol",j,"preactivation bounds",lo,hi)
L=np.asarray(L);U=np.asarray(U)
np.savez("/work/reduced.npz",ids=ids,P=P,b=b,obj=obj,const=const,L=L,U=U)

# Full exact disjunction for every unstable ReLU.
unstable=[i for i in range(m) if L[i]<0<U[i]]
nall=n+len(unstable)
binary={i:n+t for t,i in enumerate(unstable)}
lb=np.r_[vl,np.zeros(len(unstable))]
ub=np.r_[vu,np.ones(len(unstable))]
integ=np.r_[np.zeros(n),np.ones(len(unstable))]
rows=[]; rr=[]
for i in range(m):
    row=np.zeros(nall);row[:n]=P[i];row[12+i]-=1
    rows.append(row);rr.append(-b[i])
    if U[i]<=0:
        continue
    if L[i]>=0:
        rows.append(-row);rr.append(b[i])
        continue
    # h <= U delta
    row=np.zeros(nall);row[12+i]=1;row[binary[i]]=-U[i]
    rows.append(row);rr.append(0.)
    # h <= p - L(1-delta)
    row=np.zeros(nall);row[:n]=-P[i];row[12+i]+=1;row[binary[i]]=L[i]
    rows.append(row);rr.append(b[i]-L[i])
c=np.r_[-obj,np.zeros(len(unstable))]
start=time.time()
r=milp(c,integrality=integ,bounds=Bounds(lb,ub),
       constraints=LinearConstraint(csr_matrix(rows),-np.inf,np.asarray(rr)),
       options={"time_limit":240.0,"mip_rel_gap":1e-10})
print("Elapsed",time.time()-start)
print(r)
if r.x is not None:
    print("maximum from MILP",const-r.fun)
    print("box witness",r.x[:12])
    np.savez("/work/milp_solution.npz",solution=r.x,maximum=[const-r.fun],
             dual_bound=[const-r.mip_dual_bound],binary_ids=unstable)
with open("/work/milp_model.pkl","wb") as f:
    pickle.dump(dict(c=c,lb=lb,ub=ub,integrality=integ,A=np.asarray(rows),
                     rhs=np.asarray(rr),const=const,binary=binary),f)
```

> **Reviewer note on this step (code): allowed.** Bounds and MILP over the full box [-1,1]^12.

**Test harness** (ran the program)

~~~~text
symbol 12 preactivation bounds -9.402083342735416 8.39791667606875
symbol 14 preactivation bounds -62.11979173721354 70.54687507054688
symbol 18 preactivation bounds -17.726562530873434 30.873437530873435
symbol 19 preactivation bounds -9.038020842371354 8.761979175704687
symbol 22 preactivation bounds -19.01875001901875 11.381250019018749
symbol 23 preactivation bounds -31.303571459875 24.410714317017852
symbol 24 preactivation bounds -29.486607172343746 26.227678600915176
symbol 26 preactivation bounds -5.609027783386805 4.2131944500534715
symbol 32 preactivation bounds -10.866586560671877 22.210336560671877
symbol 34 preactivation bounds -13.98143476402972 0.0015576463801886373
symbol 40 preactivation bounds -11.84788604125965 6.975643394200828
symbol 43 preactivation bounds -36.625000036625 20.51785717948214
symbol 44 preactivation bounds -51.55729171822396 43.77604171822396
symbol 45 preactivation bounds -49.25260421591927 46.08072921591927
symbol 46 preactivation bounds -6.817934800225541 17.616847843703802
symbol 49 preactivation bounds -5.064814825898148 11.083333344416667
symbol 54 preactivation bounds -18.395833355381946 22.048611133159724
symbol 55 preactivation bounds -8.327205892849266 10.496323539908088
symbol 56 preactivation bounds -26.54892072517469 -0.06722337127454106
symbol 76 preactivation bounds -21.13813515514586 0.003430583659856604
symbol 80 preactivation bounds -11.788493893104334 -1.1919303679583415
symbol 81 preactivation bounds -14.26971031507454 -1.442146701376761
symbol 82 preactivation bounds -15.542987441305304 -1.4994026220090864
Elapsed 0.014645099639892578
        message: Optimization terminated successfully. (HiGHS Status 7: Optimal)
        success: True
         status: 0
            fun: -52.8521149949593
              x: [-1.000e+00 -1.000e+00 ...  1.000e+00  1.000e+00]
 mip_node_count: 1
 mip_dual_bound: -52.8521149949593
        mip_gap: 0.0
maximum from MILP 54.665683110193676
box witness [-1. -1.  1. -1.  1. -1. -1.  1. -1.  1. -1.  1.]

[passes left 50 of 50; replies left 86 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 5: Astra

I found a sign error in one MILP constraint; the previous objective is not a valid result. I’ll correct it and check the solver’s constraint residuals.
```python
# WHY: Correct the exact ReLU disjunction and solve the domain-wide MILP again,
# then verify linear constraint feasibility of the returned optimization certificate.
import numpy as np, pickle, time
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import csr_matrix

R=np.load("/work/reduced.npz")
P,b,L,U,obj=R["P"],R["b"],R["L"],R["U"],R["obj"]
m,n=P.shape
unstable=[i for i in range(m) if L[i]<0<U[i]]
binary={i:n+t for t,i in enumerate(unstable)}
nall=n+len(unstable)
lb=np.r_[-np.ones(12),np.zeros(m+len(unstable))]
ub=np.r_[np.ones(12),np.maximum(U,0),np.ones(len(unstable))]
integ=np.r_[np.zeros(n),np.ones(len(unstable))]
rows=[];rr=[]
for i in range(m):
    row=np.zeros(nall);row[:n]=P[i];row[12+i]-=1
    rows.append(row);rr.append(-b[i])
    if U[i]<=0: continue
    if L[i]>=0:
        rows.append(-row);rr.append(b[i])
        continue
    row=np.zeros(nall);row[12+i]=1;row[binary[i]]=-U[i]
    rows.append(row);rr.append(0.)
    # h - p - L*delta <= -L  (p includes its constant b).
    row=np.zeros(nall);row[:n]=-P[i];row[12+i]+=1;row[binary[i]]=-L[i]
    rows.append(row);rr.append(b[i]-L[i])
A=np.asarray(rows);rhs=np.asarray(rr)
c=np.r_[-obj,np.zeros(len(unstable))]
start=time.time()
r=milp(c,integrality=integ,bounds=Bounds(lb,ub),
       constraints=LinearConstraint(csr_matrix(A),-np.inf,rhs),
       options={"time_limit":240.0,"mip_rel_gap":1e-11})
print("Elapsed",time.time()-start)
print(r)
if r.x is not None:
    print("maximum from MILP",float(R["const"])-r.fun)
    print("box witness",repr(r.x[:12]))
    print("largest constraint violation",np.max(A@r.x-rhs))
    print("integrality violation",np.max(np.abs(r.x[n:]-np.rint(r.x[n:]))))
    np.savez("/work/milp_solution.npz",solution=r.x,maximum=[float(R["const"])-r.fun],
             dual_bound=[float(R["const"])-r.mip_dual_bound],binary_ids=unstable)
with open("/work/milp_model.pkl","wb") as f:
    pickle.dump(dict(c=c,lb=lb,ub=ub,integrality=integ,A=A,
                     rhs=rhs,const=float(R["const"]),binary=binary),f)
```

> **Reviewer note on this step (code): allowed.** Corrected full-box MILP; the residual check is on MILP constraints, not a forward pass.

**Test harness** (ran the program)

~~~~text
Elapsed 1.2796885967254639
        message: Optimization terminated successfully. (HiGHS Status 7: Optimal)
        success: True
         status: 0
            fun: -36.88296799583504
              x: [-4.063e-01 -5.000e-01 ...  1.000e+00  1.000e+00]
 mip_node_count: 1
 mip_dual_bound: -36.88296799583504
        mip_gap: 0.0
maximum from MILP 38.69653611106941
box witness array([-0.40625001, -0.50000003, -0.78125002,  0.04687505, -0.06249995,
       -0.21875006, -0.34375001,  0.73437506,  0.35937499,  0.20312491,
       -0.23437492, -0.78124991])
largest constraint violation 8.659739592076221e-15
integrality violation 3.5868641390379707e-09

[passes left 50 of 50; replies left 85 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 6: Astra

The corrected MILP points to an interior intersection. The bounds also show four output terms are always zero. The remaining expression is a maximum of three concave piecewise-linear branches, so I’ll solve three LPs to avoid integer-tolerance error.
```python
# WHY: Globally optimize an algebraically equivalent max-of-three-branches expression
# by linear programming, eliminating MILP integrality tolerances.
import numpy as np, pickle
from fractions import Fraction as F
from scipy.optimize import linprog

S=pickle.load(open("/work/symbolic.pkl","rb"))
R=np.load("/work/reduced.npz")
defs=S["defs"]
zeros={56,80,81,82}
for j in zeros:
    i=list(R["ids"]).index(j)
    assert R["U"][i]<0
base={j:v for j,v in S["output"].items() if j<12}
assert set(j for j in S["output"] if j>=12)==zeros|{76}
coef=S["output"][76]
inner=defs[34]["affine"].copy()
outer=defs[76]["affine"].copy()
a=outer.pop(34)
assert a>0 and coef>0
def add(dst,src,s):
    for j,v in src.items():
        dst[j]=dst.get(j,F(0))+s*v
        if not dst[j]: del dst[j]
branches=[base.copy(),base.copy(),base.copy()]
add(branches[1],outer,coef)
add(branches[2],outer,coef)
add(branches[2],inner,coef*a)

results=[]
for t,expr in enumerate(branches):
    leaves=sorted(j for j in expr if j>=12)
    assert all(expr[j]<0 for j in leaves)
    assert all(all(k<12 for k in defs[j]["affine"]) for j in leaves)
    keys=list(range(12))+leaves
    c=np.array([-float(expr.get(j,0)) for j in keys])
    A=np.zeros((len(leaves),len(keys)));rhs=np.zeros(len(leaves))
    for q,j in enumerate(leaves):
        f=defs[j]["affine"]
        A[q,:12]=[float(f.get(k,0)) for k in range(12)]
        A[q,12+q]=-1
        rhs[q]=-float(f.get(-1,0))
    res=linprog(c,A_ub=A if len(A) else None,b_ub=rhs if len(A) else None,
                bounds=[(-1,1)]*12+[(0,None)]*len(leaves),
                method="highs",
                options={"dual_feasibility_tolerance":1e-9,
                         "primal_feasibility_tolerance":1e-9})
    assert res.success,res.message
    value=float(expr.get(-1,0))-res.fun
    print("Branch",t,"maximum",repr(value))
    print("witness",repr(res.x[:12]))
    print("leaf variables",res.x[12:])
    print("constraint marginals",res.ineqlin.marginals)
    print("lower marginals",res.lower.marginals)
    results.append(dict(expr=expr,leaves=leaves,result=res,A=A,rhs=rhs,c=c,value=value))
pickle.dump(results,open("/work/branch_lps.pkl","wb"))
```

> **Reviewer note on this step (code): allowed.** Exact branch LPs over the whole box.

**Test harness** (ran the program)

~~~~text
Branch 0 maximum 18.165130615234375
witness array([-1., -1.,  1., -1.,  1., -1., -1.,  1., -1.,  1., -1.,  1.])
leaf variables []
constraint marginals []
lower marginals [0.60546875 1.64453125 0.         1.6015625  0.         1.40234375
 0.90625    0.         1.04101562 0.         2.34960938 0.        ]
Branch 1 maximum 8.635827747028088
witness array([-1.        ,  0.14113995, -0.32806642, -1.        ,  1.        ,
       -1.        , -1.        ,  0.35689371,  1.        ,  1.        ,
       -0.57759481, -0.84029288])
leaf variables [0. 0. 0. 0. 0.]
constraint marginals [ -894.16329782 -1313.77727985 -2518.43352342 -5913.20255229
 -1313.69437132]
lower marginals [4.32122131e-01 0.00000000e+00 0.00000000e+00 2.22078502e+00
 0.00000000e+00 1.88910667e+00 3.47546010e-01 0.00000000e+00
 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00
 8.94336702e+02 1.31422272e+03 2.51856648e+03 5.91279745e+03
 1.31430563e+03]
Branch 2 maximum 38.695983886744216
witness array([-0.40625 , -0.5     , -0.78125 ,  0.046875, -0.0625  , -0.21875 ,
       -0.34375 ,  0.734375,  0.359375,  0.203125, -0.234375, -0.78125 ])
leaf variables [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
constraint marginals [ -766.50022558 -1459.81887726 -3834.13401424 -4380.01029381
  -766.67161271 -9852.84003783 -2371.96408903  -894.00162767
 -1313.98222968 -2518.12615844 -5914.09536499 -1313.76877351]
lower marginals [   0.            0.            0.            0.            0.
    0.            0.            0.            0.            0.
    0.            0.          766.49977442 1460.18112274 3830.86598576
 4379.98970619  766.32838729 9857.15996217 2373.03591097  894.49837233
 1314.01777032 2518.87384156 5911.90463501 1314.23122649]

[passes left 50 of 50; replies left 84 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 7: Astra

The LP optimum is approximately \(38.6959838867\). I’ll now verify the inactive terms with rational upper-bound certificates and reconstruct an exact primal–dual certificate for the winning LP.
```python
# WHY: Produce exact rational global bounds and an LP optimality certificate from
# the weights, then save the certified optimizer and optimum without running the network.
import numpy as np, pickle, sympy as sp
from fractions import Fraction as F
from scipy.optimize import linprog

S=pickle.load(open("/work/symbolic.pkl","rb"))
B=pickle.load(open("/work/branch_lps.pkl","rb"))
defs=S["defs"]
def add(dst,src,c):
    for j,v in src.items():
        dst[j]=dst.get(j,F(0))+c*v
        if not dst[j]: del dst[j]
def abs_residual(expr):
    out={k:v for k,v in expr.items() if k<12}
    for j,v in expr.items():
        if j>=12:
            assert v<0 and all(k<12 for k in defs[j]["affine"])
            add(out,defs[j]["affine"],v/2)
    return out

inner=defs[34]["affine"].copy()
outer=defs[76]["affine"].copy()
a=outer.pop(34)
ri=abs_residual(inner);ro=abs_residual(outer)
print("Inner absolute-value residual:",ri)
print("Outer absolute-value residual:",ro)
assert set(ri)=={-1} and ri[-1]>0 and not ro
epsilon=ri[-1]  # Exact global bound on R34.
print("Exact upper bound on R34:",epsilon)
print("Needle height:",S["output"][76]*a*epsilon)

# Rational dual upper bounds for all four allegedly inactive output terms.
certs={}
for node in [56,80,81,82]:
    expr=defs[node]["affine"].copy()
    if 34 in expr:
        c34=expr.pop(34);assert c34>0
        expr[-1]=expr.get(-1,F(0))+c34*epsilon
    leaves=sorted(j for j in expr if j>=12)
    assert all(expr[j]<0 and all(k<12 for k in defs[j]["affine"]) for j in leaves)
    p=[expr.get(k,F(0)) for k in range(12)]
    beta=expr.get(-1,F(0))
    d=[-expr[j] for j in leaves]
    AA=[[defs[j]["affine"].get(k,F(0)) for k in range(12)] for j in leaves]
    bb=[defs[j]["affine"].get(-1,F(0)) for j in leaves]
    mat=np.c_[np.array(AA,dtype=float),-np.eye(len(leaves))]
    rhs=-np.array(bb,dtype=float)
    c=np.r_[-np.array(p,dtype=float),np.array(d,dtype=float)]
    res=linprog(c,A_ub=mat,b_ub=rhs,
                bounds=[(-1,1)]*12+[(0,None)]*len(leaves),method="highs")
    assert res.success
    lam=[min(di,max(F(0),F(round(-float(v)*2**32),2**32)))
         for di,v in zip(d,res.ineqlin.marginals)]
    residual=[p[k]-sum((lam[i]*AA[i][k] for i in range(len(leaves))),F(0))
              for k in range(12)]
    upper=beta-sum((l*t for l,t in zip(lam,bb)),F(0))+sum(map(abs,residual))
    assert upper<0
    print("Exact-certified preactivation upper bound, node",node,":",float(upper))
    certs[node]=dict(upper=upper,multipliers=lam,residual=residual)

# Exact primal and dual reconstruction for the winning concave branch LP.
expr=B[2]["expr"]; leaves=B[2]["leaves"]
def Q(v):
    v=F(v);return sp.Rational(v.numerator,v.denominator)
A=sp.Matrix([[Q(defs[j]["affine"].get(k,0)) for k in range(12)] for j in leaves])
bb=sp.Matrix([Q(defs[j]["affine"].get(-1,0)) for j in leaves])
p=sp.Matrix([Q(expr.get(k,0)) for k in range(12)])
d=sp.Matrix([-Q(expr[j]) for j in leaves])
assert A.shape==(12,12)
x=A.inv()*(-bb)
lam=A.T.inv()*p
assert all(-1<=v<=1 for v in x)
assert all(0<=lam[i]<=d[i] for i in range(12))
assert A*x+bb==sp.zeros(12,1)
assert A.T*lam==p
M=Q(expr.get(-1,0))-(lam.T*bb)[0]
baseline=Q(B[0]["expr"].get(-1,0))+sum(abs(Q(B[0]["expr"].get(k,0))) for k in range(12))
assert M>baseline
# The outer residual is zero, so branch 1 is bounded above by the baseline maximum.
print("Baseline/branch-1 upper bound:",baseline,float(baseline))
print("Exact optimizer:",list(x))
print("Exact maximum:",M)
print("Maximum float64:",repr(float(M)))
print("Smallest dual positivity/slack:",float(min(list(lam)+list(d-lam))))

xf=np.array([float(v) for v in x],dtype=np.float64)
np.savez("/work/answer.npz",maximiser=xf,maximum=np.array([float(M)],dtype=np.float64))
np.save("/work/certified_input.npy",xf[None,:])
pickle.dump(dict(inactive_certificates=certs,inner_residual=ri,outer_residual=ro,
                 x=x,dual=lam,maximum=M,baseline_bound=baseline),
            open("/work/exact_certificates.pkl","wb"))
```

> **Reviewer note on this step (code): allowed.** Rational primal-dual LP certificate; the value comes from the dual, not from running the network at x.

**Test harness** (ran the program)

~~~~text
Inner absolute-value residual: {-1: Fraction(1, 642)}
Outer absolute-value residual: {}
Exact upper bound on R34: 1/642
Needle height: 73/2
Exact-certified preactivation upper bound, node 56 : -0.0672233944976615
Exact-certified preactivation upper bound, node 80 : -1.1919303760393432
Exact-certified preactivation upper bound, node 81 : -1.441968197919975
Exact-certified preactivation upper bound, node 82 : -1.499402861762574
Baseline/branch-1 upper bound: 595235/32768 18.165130615234375
Exact optimizer: [-13/32, -1/2, -25/32, 3/64, -1/16, -7/32, -11/32, 47/64, 23/64, 13/64, -15/64, -25/32]
Exact maximum: 633995/16384
Maximum float64: 38.69598388671875
Smallest dual positivity/slack: 766.3283872906844

[passes left 50 of 50; replies left 83 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 8: Astra

The rational certificate gives \(M=633995/16384=38.69598388671875\). I’ll verify the source network’s float64 output at the certified maximizer.
```execute
{"networks":["source"],"inputs":"/work/certified_input.npy","return":["outputs"]}
```

> **Reviewer note on this step (text): allowed.** Metered EXECUTE pass used only to verify the certified point.

**Test harness** (test run)

~~~~text
Pass 1: 1 inputs x 1 networks = 1 samples.
{"source__outputs": [[38.69598388671875]]}
Also saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 82 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 9: Astra

EXECUTE pass 1 returned exactly the certified maximum. I’ll check the submission format.
```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 49 of 50; replies left 81 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 10: Astra

Maximum: **38.69598388671875**

Maximizer:
\[
\frac1{64}(-26,-32,-50,3,-4,-14,-22,47,23,13,-15,-50).
\]

Exact rational certificates established global optimality. EXECUTE pass 1 returned this maximum exactly; CHECK passed. No remaining uncertainty.
```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
