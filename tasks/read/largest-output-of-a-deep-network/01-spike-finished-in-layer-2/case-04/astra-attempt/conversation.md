# Conversation: Find a network's largest output (spike finished in layer 2), case 04

| | |
|---|---|
| Task | [Find a network's largest output](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 7 |
| Test runs used | 1 of 50 |
| Thinking time | 5 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver composed the network symbolically in exact rationals, layer by layer. Normalised ReLU atoms were deduplicated, and relu(c*g) for c<0 was rewritten as (-c)*relu(g)+c*g, so paired opposite-orientation units collapsed to affine passthroughs. The output reduced to affine L(x) plus 4950*relu(q), where q is a small constant minus |affine| penalties over 12 first-layer hinges. It solved the affine-branch and hinge-branch LPs over the box, solved the 12x12 system A x + d = 0 exactly for the witness, and certified the maximum 82943/32768 with a rational dual certificate.

**Rule check (followed the rules):** The solver found and certified the maximum by exact symbolic reduction, LPs over the full box and a rational dual certificate, and checked the witness with one EXECUTE pass. The constraint-residual check in reply 4 is part of verifying the certificate, not a forward pass.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the weight structure, then use weight analysis or domain-wide optimization to find a certified maximum and witness.

```python
# WHY: Inspect only the supplied weights and biases to identify structure for exact analysis.
import numpy as np
for k in range(1,8):
    A=np.asarray(W[f"W{k}"])
    b=np.asarray(W[f"b{k}"])
    print("layer", k, "shape", A.shape, "nonzeros", np.count_nonzero(A),
          "range", (A.min(),A.max()), "rank", np.linalg.matrix_rank(A))
    print(" row nonzero counts:", np.unique(np.count_nonzero(A,axis=1),return_counts=True))
    print(" bias:", b)
    u=np.unique(A)
    print(" weight values:", u if len(u)<70 else
          {"count":len(u),"first":u[:12],"last":u[-12:]})
np.savez("/work/source_weights.npz", **{key:np.array(value) for key,value in W.items()})
```

> **Reviewer note on this step (code): allowed.** Computes only statistics of the weights, with no input involved.

**Test harness** (ran the program)

~~~~text
layer 1 shape (64, 12) nonzeros 749 range (np.float64(-17.5), np.float64(18.5)) rank 12
 row nonzero counts: (array([10, 11, 12]), array([ 2, 15, 47]))
 bias: [  2.4140625   -5.7734375   -2.2734375    2.77441406  -0.20898438
  -0.75585938  -5.09375     -0.60351562 -11.09765625   1.55859375
   3.74804688  -1.10351562   4.546875     0.24511719 -11.31640625
  -4.72265625   0.76953125  -6.43164062  -1.62695312   0.13085938
  -1.87402344  -2.8671875    5.359375    -2.546875     2.18945312
  -0.98046875  10.1875      -0.4609375   -8.49609375   3.96484375
   0.24511719  -0.60351562   3.03320312  -3.65722656   0.5234375
  -2.18945312   3.69921875   2.8671875    3.0234375   -0.765625
  -6.43164062  -0.26171875   6.43164062  -6.06640625   8.7578125
   2.546875     5.65820312   3.96484375   4.72265625  11.546875
   1.10351562   4.24804688  11.546875     3.65722656  -0.92480469
   0.4609375    0.20898438  -0.3828125   -3.96484375  -2.6796875
   3.25390625  -1.5390625    0.3828125   -3.1171875 ]
 weight values: {'count': 144, 'first': array([-17.5  , -14.5  , -11.75 , -11.5  , -10.75 , -10.5  ,  -9.75 ,
        -9.25 ,  -9.   ,  -8.5  ,  -6.625,  -6.5  ]), 'last': array([ 6.25,  6.5 ,  6.75,  7.25,  7.5 ,  7.75,  8.  , 10.  , 10.25,
       11.5 , 13.25, 18.5 ])}
layer 2 shape (64, 64) nonzeros 2887 range (np.float64(-76.0), np.float64(76.0)) rank 24
 row nonzero counts: (array([28, 35, 38, 40, 41, 43, 44, 46, 47, 48, 49, 50, 51, 54, 56]), array([1, 2, 3, 6, 5, 9, 6, 3, 3, 9, 8, 2, 2, 3, 2]))
 bias: [  11.15429688   31.0234375    32.109375    -28.34375      10.87109375
   11.15429688   31.99609375  -22.30859375  -89.26953125   41.2578125
   22.56542969  131.19140625    8.04589844  -90.26171875   29.88671875
  -20.62890625  -46.7578125    -2.96484375  -65.359375    -32.18359375
  119.546875    -21.7421875   -32.18359375   12.72851562   -1.37207031
  -18.921875      4.33789062   89.26953125  -12.72851562    0.25
    8.67578125   25.45703125   56.6875      -54.8828125    -9.21875
   41.2578125   -31.0234375    -9.21875      16.0546875   -59.80859375
   23.37890625   30.26953125   27.44140625  -16.0546875    -2.16894531
   16.33984375    2.96484375    5.48828125  -13.72070312  -90.26171875
   65.59570312  -44.63476562   60.5390625   -18.921875     15.51171875
  -32.79785156   -7.99902344  -43.484375   -119.546875     59.80859375
   18.921875     18.4375      -60.5390625   -46.7578125 ]
 weight values: {'count': 87, 'first': array([-76., -60., -56., -48., -44., -38., -36., -32., -30., -28., -24.,
       -22.]), 'last': array([19., 20., 22., 24., 28., 32., 36., 38., 44., 48., 60., 76.])}
layer 3 shape (64, 64) nonzeros 2647 range (np.float64(-38.0), np.float64(40.0)) rank 22
 row nonzero counts: (array([ 1, 29, 30, 32, 35, 36, 38, 40, 41, 44, 45, 47, 49, 51]), array([1, 3, 3, 3, 3, 3, 3, 9, 3, 6, 6, 9, 3, 9]))
 bias: [ 22.55078125  -2.25       -24.98046875  18.10351562   0.33496094
  -6.921875    -6.265625    -1.73046875  -5.9921875  -19.89648438
  37.25390625  -9.3
... [5429 more characters in messages.jsonl]
~~~~

### Step 2: Astra

Many rows appear to be signed, scaled duplicates. I’ll simplify them exactly using ReLU identities, without evaluating the network at any input.

```python
# WHY: Derive an exact symbolic identity for the network from its weights.
# This manipulates affine expressions and ReLU symbols, not pointwise activations.
import numpy as np
from fractions import Fraction as F
import pickle

Z=np.load("/work/source_weights.npz")
CONST=-1
def add_scaled(dst, src, scale):
    if not scale:
        return
    for j,v in src.items():
        t=dst.get(j,F(0))+scale*v
        if t:
            dst[j]=t
        else:
            dst.pop(j,None)

atoms={}
atom_lookup={}
next_atom=12

def relu_symbol(e):
    global next_atom
    if not e:
        return {}
    # Each atom is nonnegative everywhere. These simplifications are global.
    if all(j == CONST or j >= 12 for j in e):
        if all(v >= 0 for v in e.values()):
            return e.copy()
        if all(v <= 0 for v in e.values()):
            return {}
    order=sorted(e, key=lambda j:(j == CONST,j))
    c=e[order[0]]
    g={j:v/c for j,v in e.items()}
    key=tuple(sorted(g.items()))
    if key not in atom_lookup:
        atom_lookup[key]=next_atom
        atoms[next_atom]=g
        next_atom+=1
    a=atom_lookup[key]
    if c>0:
        return {a:c}
    # relu(c*g) = (-c)*relu(g) + c*g for c < 0.
    result=e.copy()
    result[a]=result.get(a,F(0))-c
    return result

h=[{j:F(1)} for j in range(12)]
layer_expr=[]
for k in range(1,7):
    A=Z[f"W{k}"]
    b=Z[f"b{k}"]
    pre=[]
    for i in range(64):
        e={CONST:F(float(b[i]))} if b[i] else {}
        for j in np.flatnonzero(A[i]):
            add_scaled(e,h[j],F(float(A[i,j])))
        pre.append(e)
    old=next_atom
    h=[relu_symbol(e) for e in pre]
    layer_expr.append((pre,h))
    print("layer",k,"new atoms",next_atom-old,
          "preactivation term counts",sorted(set(len(e) for e in pre)))
out={CONST:F(float(Z["b7"][0]))}
for j in np.flatnonzero(Z["W7"][0]):
    add_scaled(out,h[j],F(float(Z["W7"][0,j])))
print("OUTPUT SYMBOLIC COEFFICIENTS:",out)
# Recursively report only the ReLU atoms on which the output actually depends.
needed=set(j for j in out if j>=12)
todo=list(needed)
while todo:
    a=todo.pop()
    for j in atoms[a]:
        if j>=12 and j not in needed:
            needed.add(j)
            todo.append(j)
print("OUTPUT-RELEVANT ATOMS:",len(needed))
for a in sorted(needed):
    print("atom",a,"= relu",atoms[a])
with open("/work/symbolic.pkl","wb") as f:
    pickle.dump({"atoms":atoms,"output":out,"layers":layer_expr,
                 "needed":needed},f)
```

> **Reviewer note on this step (code): allowed.** Exact symbolic rewriting of the network as affine expressions and ReLU atoms, valid on the whole domain, with no pointwise evaluation.

**Test harness** (ran the program)

~~~~text
layer 1 new atoms 28 preactivation term counts [11, 12, 13]
layer 2 new atoms 24 preactivation term counts [10, 11, 12, 13, 25]
layer 3 new atoms 21 preactivation term counts [1, 11, 12, 13]
layer 4 new atoms 22 preactivation term counts [1, 11, 12, 13]
layer 5 new atoms 21 preactivation term counts [1, 11, 12, 13]
layer 6 new atoms 21 preactivation term counts [1, 10, 11, 12, 13]
OUTPUT SYMBOLIC COEFFICIENTS: {-1: Fraction(-93261, 32768), 1: Fraction(-113, 512), 2: Fraction(-3, 512), 7: Fraction(95, 512), 6: Fraction(223, 512), 3: Fraction(-95, 512), 8: Fraction(41, 512), 11: Fraction(-101, 512), 4: Fraction(-77, 512), 5: Fraction(25, 512), 9: Fraction(431, 512), 0: Fraction(115, 512), 10: Fraction(223, 512), 59: Fraction(4950, 1)}
OUTPUT-RELEVANT ATOMS: 13
atom 14 = relu {-1: Fraction(-291, 112), 0: Fraction(1, 1), 1: Fraction(2, 7), 2: Fraction(-11, 7), 3: Fraction(-9, 7), 4: Fraction(-12, 7), 5: Fraction(16, 7), 6: Fraction(-29, 7), 7: Fraction(4, 7), 8: Fraction(16, 7), 9: Fraction(-10, 7), 10: Fraction(-31, 7), 11: Fraction(46, 7)}
atom 15 = relu {-1: Fraction(2841, 320), 0: Fraction(1, 1), 1: Fraction(-21, 5), 2: Fraction(19, 5), 3: Fraction(43, 5), 4: Fraction(-31, 5), 5: Fraction(-5, 1), 6: Fraction(-7, 5), 7: Fraction(-11, 5), 8: Fraction(-16, 5), 9: Fraction(21, 5), 10: Fraction(14, 5), 11: Fraction(-8, 1)}
atom 17 = relu {-1: Fraction(-129, 256), 0: Fraction(1, 1), 1: Fraction(-5, 12), 2: Fraction(-7, 24), 3: Fraction(-13, 24), 4: Fraction(7, 12), 5: Fraction(-3, 4), 6: Fraction(-19, 24), 7: Fraction(17, 12), 8: Fraction(-5, 4), 9: Fraction(35, 12), 10: Fraction(-1, 4), 11: Fraction(5, 24)}
atom 20 = relu {-1: Fraction(-1919, 192), 0: Fraction(1, 1), 1: Fraction(5, 1), 2: Fraction(2, 1), 3: Fraction(-5, 3), 4: Fraction(-5, 1), 5: Fraction(41, 3), 6: Fraction(-7, 1), 7: Fraction(-6, 1), 8: Fraction(-5, 3), 9: Fraction(31, 3), 10: Fraction(-13, 3), 11: Fraction(38, 3)}
atom 21 = relu {-1: Fraction(-565, 352), 0: Fraction(1, 1), 1: Fraction(-3, 11), 2: Fraction(1, 1), 3: Fraction(16, 11), 4: Fraction(2, 11), 5: Fraction(12, 11), 6: Fraction(-30, 11), 7: Fraction(-14, 11), 8: Fraction(-38, 11), 9: Fraction(45, 11), 10: Fraction(-17, 11), 11: Fraction(13, 11)}
atom 23 = relu {-1: Fraction(2897, 448), 0: Fraction(1, 1), 1: Fraction(-32, 7), 2: Fraction(6, 7), 3: Fraction(19, 7), 4: Fraction(-18, 7), 5: Fraction(-40, 7), 6: Fraction(-11, 7), 7: Fraction(20, 7), 8: Fraction(2, 7), 9: Fraction(2, 1), 10: Fraction(1, 7), 11: Fraction(-40, 7)}
atom 26 = relu {-1: Fraction(3293, 960), 0: Fraction(1, 1), 1: Fraction(-1, 1), 2: Fraction(17, 15), 3: Fraction(37, 15), 4: Fraction(-14, 5), 5: Fraction(8, 15), 6: Fraction(-49, 15), 7: Fraction(-37, 15), 8: Fraction(-1, 1), 9: Fraction(2, 15), 10: Fraction(2, 15), 11: Fraction(-34, 15)}
atom 30 = relu {-1: Fraction(343, 160), 0: Fraction(1, 1), 1: Fraction(-4, 5), 2: Fraction(-21, 10), 3: Fraction(13, 5), 4: Fraction(-2, 5), 5: Fraction(-1, 1), 6: Fraction(-13, 10), 8: Fraction(-21, 10), 9: Fraction(3, 
... [1860 more characters in messages.jsonl]
~~~~

### Step 3: Astra

The exact reduction leaves an affine output plus one positive-weight ReLU whose argument is concave. The global maximum is therefore the larger of two LP optima. I’ll solve both over the full box.

```python
# WHY: Optimize the exact symbolic network identity over the whole box using LPs.
# No network is evaluated at a chosen input.
import pickle
import numpy as np
from fractions import Fraction as F
from scipy.optimize import linprog

with open("/work/symbolic.pkl","rb") as f:
    S=pickle.load(f)
out=S["output"]
atoms=S["atoms"]
top=[j for j in out if j>=12]
assert len(top)==1
a=top[0]
K=out[a]
assert K>0
q=atoms[a]
children=sorted(j for j in q if j>=12)
assert all(q[j]<0 for j in children)
assert all(all(t<12 for t in atoms[j]) for j in children)

c=np.array([float(out.get(i,F(0))) for i in range(12)])
c0=out.get(-1,F(0))
A=np.array([[float(atoms[j].get(i,F(0))) for i in range(12)] for j in children])
d=np.array([float(atoms[j].get(-1,F(0))) for j in children])
v=np.array([float(q.get(i,F(0))) for i in range(12)])
s=np.array([float(q[j]) for j in children])
q0=q.get(-1,F(0))

# y=max(L, L+K*q). Each negative hinge in q has an exact epigraph LP.
r0=linprog(-c,bounds=[(-1,1)]*12,method="highs")
n=len(children)
objective=np.concatenate((-(c+float(K)*v), -float(K)*s))
Aub=np.hstack((A,-np.eye(n)))
rub=linprog(objective,A_ub=Aub,b_ub=-d,
            bounds=[(-1,1)]*12+[(0,None)]*n,method="highs",
            options={"primal_feasibility_tolerance":1e-9,
                     "dual_feasibility_tolerance":1e-9})
print("affine branch:",r0.message)
print("affine branch optimum:",float(c0)-r0.fun)
print("hinge branch:",rub.message)
print("hinge branch optimum:",float(c0+K*q0)-rub.fun)
print("hinge branch witness:",repr(rub.x[:12]))
print("epigraph variables:",rub.x[12:])

# Rewrite q exactly using relu(g)=(g+abs(g))/2.
residual={j:val for j,val in q.items() if j<12}
beta={}
for j in children:
    beta[j]=-q[j]/2
    for t,val in atoms[j].items():
        value=residual.get(t,F(0))+q[j]*val/2
        if value:
            residual[t]=value
        else:
            residual.pop(t,None)
print("q after replacing hinges by absolute values:")
print("affine residual:",residual)
print("absolute-value penalties:",beta)
print("output scale:",K)
with open("/work/optimization.pkl","wb") as f:
    pickle.dump({"children":children,"beta":beta,"residual":residual,
                 "K":K,"lp0":r0,"lp1":rub},f)
```

> **Reviewer note on this step (code): allowed.** Exact epigraph LPs over the full box [-1,1]^12 derived from the symbolic identity, returning the optima and a witness.

**Test harness** (ran the program)

~~~~text
affine branch: Optimization terminated successfully. (HiGHS Status 7: Optimal)
affine branch optimum: 0.165618896484375
hinge branch: Optimization terminated successfully. (HiGHS Status 7: Optimal)
hinge branch optimum: 2.531219482418237
hinge branch witness: array([-0.25    , -0.03125 ,  0.578125, -0.78125 , -0.046875, -0.078125,
        0.40625 , -0.109375, -0.671875, -0.046875, -0.328125,  0.703125])
epigraph variables: [0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
q after replacing hinges by absolute values:
affine residual: {-1: Fraction(1, 900)}
absolute-value penalties: {14: Fraction(7, 180), 15: Fraction(2, 45), 17: Fraction(8, 75), 20: Fraction(2, 75), 21: Fraction(11, 225), 23: Fraction(7, 90), 26: Fraction(1, 10), 30: Fraction(1, 18), 32: Fraction(2, 15), 34: Fraction(4, 225), 36: Fraction(7, 60), 37: Fraction(7, 30)}
output scale: 4950

[passes left 50 of 50; replies left 87 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 4: Astra

The LP maximum is about 2.53121948242. I’ll now certify it with exact rational arithmetic and save the witness.

```python
# WHY: Produce an exact global optimization certificate and its feasible witness.
# The certificate bounds both branches of the symbolic identity over the full box.
import pickle
import numpy as np
import sympy as sp
from fractions import Fraction as F

with open("/work/symbolic.pkl","rb") as f:
    S=pickle.load(f)
with open("/work/optimization.pkl","rb") as f:
    O=pickle.load(f)
def rat(v):
    v=F(v)
    return sp.Rational(v.numerator,v.denominator)

out=S["output"]
atoms=S["atoms"]
children=O["children"]
A=sp.Matrix([[rat(atoms[j].get(i,0)) for i in range(12)] for j in children])
d=sp.Matrix([rat(atoms[j].get(-1,0)) for j in children])
c=sp.Matrix([rat(out.get(i,0)) for i in range(12)])
c0=rat(out.get(-1,0))
K=rat(O["K"])
assert set(O["residual"])=={-1}
delta=rat(O["residual"][-1])
penalty=sp.Matrix([K*rat(O["beta"][j]) for j in children])

# The residual constraints A*x+d=0 give a feasible primal witness.
xstar=A.inv()*(-d)
assert all(-1<=t<=1 for t in xstar)
assert A*xstar+d==sp.zeros(12,1)

# Dual certificate: c=A.T*u and |u_i|<=penalty_i imply
# L(x)+K*q(x) <= c0+K*delta-u.T*d everywhere.
u=A.T.inv()*c
assert A.T*u==c
margins=[penalty[i]-abs(u[i]) for i in range(12)]
assert all(t>0 for t in margins)
M1=sp.simplify(c0+K*delta-(u.T*d)[0])
M0=c0+sum(abs(t) for t in c)
assert M1>M0

print("exact maximiser:",list(xstar))
print("exact affine-branch bound:",M0)
print("exact global maximum:",M1)
print("maximum float64:",float(M1))
print("minimum dual inequality margin:",min(margins))
print("maximiser float64:",[float(t) for t in xstar])
np.savez("/work/answer.npz",
         maximiser=np.array([float(t) for t in xstar],dtype=np.float64),
         maximum=np.array([float(M1)],dtype=np.float64))
with open("/work/certificate.txt","w") as f:
    f.write("Global symbolic reduction and rational dual certificate\n")
    f.write("A="+str(A)+"\nd="+str(d)+"\n")
    f.write("c="+str(c)+"\nc0="+str(c0)+"\n")
    f.write("K="+str(K)+"\ndelta="+str(delta)+"\n")
    f.write("penalty="+str(penalty)+"\nu="+str(u)+"\n")
    f.write("xstar="+str(xstar)+"\nM0="+str(M0)+"\nM="+str(M1)+"\n")
```

> **Reviewer note on this step (code): allowed.** The witness solves weight-derived linear constraints and the maximum comes from a rational dual certificate; the residual assert only checks the LP constraint, not a forward pass to read an output.

**Test harness** (ran the program)

~~~~text
exact maximiser: [-1/4, -1/32, 37/64, -25/32, -3/64, -5/64, 13/32, -7/64, -43/64, -3/64, -21/64, 45/64]
exact affine-branch bound: 5427/32768
exact global maximum: 82943/32768
maximum float64: 2.531219482421875
minimum dual inequality margin: 15586918069/177186816
maximiser float64: [-0.25, -0.03125, 0.578125, -0.78125, -0.046875, -0.078125, 0.40625, -0.109375, -0.671875, -0.046875, -0.328125, 0.703125]

[passes left 50 of 50; replies left 86 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 5: Astra

The rational certificate proves the maximum is \(82943/32768\). I’ll use one EXECUTE pass to check the network’s float64 output at the certified witness.

```execute
{"networks":["source"],"inputs":[[-0.25,-0.03125,0.578125,-0.78125,-0.046875,-0.078125,0.40625,-0.109375,-0.671875,-0.046875,-0.328125,0.703125]],"return":["outputs"]}
```

> **Reviewer note on this step (code): allowed.** The network output is obtained only through a metered EXECUTE pass.

**Test harness** (test run)

~~~~text
Pass 1: 1 inputs x 1 networks = 1 samples.
{"source__outputs": [[2.531219482421875]]}
Also saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 85 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 6: Astra

EXECUTE pass 1 returned exactly \(2.531219482421875\), matching the certified maximum. I’ll check the submission format.

```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 49 of 50; replies left 84 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 7: Astra

Maximum: **2.531219482421875**

Maximiser:
`[-0.25, -0.03125, 0.578125, -0.78125, -0.046875, -0.078125, 0.40625, -0.109375, -0.671875, -0.046875, -0.328125, 0.703125]`

Exact rational analysis certified global optimality. EXECUTE pass 1 matched the maximum exactly; CHECK passed. No remaining uncertainty.

```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
