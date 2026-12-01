# Conversation: Prove two networks agree or show a difference (split units, exact checker), case 02

| | |
|---|---|
| Task | [Prove two networks agree or show a difference](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 5 |
| Test runs used | 0 of 50 |
| Thinking time | 4 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver converted all dyadic weights to exact integers and built each unit's pre-activation as an exact affine expression, layer by layer. Each unit was assigned to a group keyed by its gcd-normalized coefficient vector (positive proportionality, scale = gcd), shared across A and B; all 1536 units came out kind 2. Each layer was then expressed in the group variables, and the two output expressions were identical (0 nonzero difference coefficients), so it submitted verdict E with these kinds, groups and scales.

**Rule check (followed the rules):** The solver built and verified an equivalence certificate purely by symbolic affine propagation and whole-box interval bounds on the weights. No EXECUTE passes were used, and there was no concrete forward pass or fitting.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll first inspect the weights and whole-box bounds, without evaluating either network at any input.
```python
# WHY: Inspect weight structure and first-layer interval bounds to guide an exact algebraic certificate.
import numpy as np, os
print("W type:", type(W))
print("keys:", list(W.keys()))
for n in ("A","B"):
    for l in range(1,5):
        w=np.asarray(W[f"{n}_W{l}"]); b=np.asarray(W[f"{n}_b{l}"])
        print(n,l,"W",w.shape,"nonzero",np.count_nonzero(w),"range",float(w.min()),float(w.max()),
              "b range",float(b.min()),float(b.max()))
    w=np.asarray(W[f"{n}_W1"]); b=np.asarray(W[f"{n}_b1"])
    r=np.sum(np.abs(w),axis=1)
    print(n,"layer 1 dead",np.sum(b+r<=0),"linear",np.sum(b-r>=0),"unstable",np.sum((b+r>0)&(b-r<0)))
np.savez("/work/weights_copy.npz", **{k:np.asarray(v) for k,v in W.items()})
print("Saved an unchanged local copy for symbolic analysis.")
```

> **Reviewer note on this step (code): allowed.** Weight statistics and whole-box interval bounds on layer 1; no input evaluated.

**Test harness** (ran the program)

~~~~text
W type: <class 'dict'>
keys: ['A_W1', 'A_b1', 'A_W2', 'A_b2', 'A_W3', 'A_b3', 'A_W4', 'A_b4', 'B_W1', 'B_b1', 'B_W2', 'B_b2', 'B_W3', 'B_b3', 'B_W4', 'B_b4']
A 1 W (256, 16) nonzero 3838 range -8.0 8.0 b range -12.0 12.0
A 2 W (256, 256) nonzero 60199 range -96.25 60.0 b range -16.0 591.875
A 3 W (256, 256) nonzero 56830 range -32.0 28.0 b range -14.0 16.0
A 4 W (1, 256) nonzero 228 range -152.0 133.0 b range -7.125 -7.125
A layer 1 dead 0 linear 0 unstable 256
B 1 W (256, 16) nonzero 3848 range -8.0 8.0 b range -12.0 12.0
B 2 W (256, 256) nonzero 60167 range -87.0 41.25 b range -15.0 591.875
B 3 W (256, 256) nonzero 56671 range -48.0 64.0 b range -16.0 11.0
B 4 W (1, 256) nonzero 229 range -142.5 152.0 b range -7.125 -7.125
B layer 1 dead 0 linear 0 unstable 256
Saved an unchanged local copy for symbolic analysis.

[passes left 50 of 50; replies left 89 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 2: Astra

I’ll build exact affine expressions, merge positively proportional ReLU units, and use interval bounds to identify units that are always zero or linear.
```python
# WHY: Construct the proposed certificate using exact integer arithmetic on dyadic weights, without evaluating any input.
import numpy as np, math, pickle, time
from functools import reduce

src = r'''
import numpy as np, math
from functools import reduce

def integer_weights(w, b):
    vals = list(np.asarray(w).flat) + list(np.asarray(b).flat)
    pairs = [float(v).as_integer_ratio() for v in vals]
    q = max(d.bit_length()-1 for a,d in pairs)
    nums = [a << (q-(d.bit_length()-1)) for a,d in pairs]
    n = np.asarray(w).size
    return (np.array(nums[:n],dtype=object).reshape(np.asarray(w).shape),
            np.array(nums[n:],dtype=object).reshape(np.asarray(b).shape), q)

def bounds(v, lows, ups):
    lo = int(v[0]); hi = int(v[0])
    for j in range(1,len(v)):
        a = int(v[j])
        if a >= 0:
            lo += a*lows[j]; hi += a*ups[j]
        else:
            lo += a*ups[j]; hi += a*lows[j]
    return lo,hi

def construct(W, verbose=True):
    cert = {n:{"kind":np.zeros((3,256),dtype=np.float64),
               "group":np.zeros((3,256),dtype=np.float64),
               "scale":np.ones((3,256),dtype=np.float64)} for n in ("A","B")}
    names = ["constant"]+[("x",j) for j in range(16)]
    lows=[1]+[-1]*16; ups=[1]+[1]*16
    h0=np.zeros((16,17),dtype=object)
    for i in range(16): h0[i,i+1]=1
    H={n:(h0.copy(),0) for n in ("A","B")}
    records=[]; groups_all=[]
    for l in range(1,4):
        Z={}; info={}; groups=[]; lookup={}
        D=len(names)
        for n in ("A","B"):
            wi,bi,ew=integer_weights(W[f"{n}_W{l}"],W[f"{n}_b{l}"])
            h,eh=H[n]
            z=wi@h
            z[:,0] += bi*(1<<eh)
            Z[n]=(z,ew+eh)
            rows=[]
            for i in range(256):
                v=z[i]
                lo,hi=bounds(v,lows,ups)
                if hi<=0:
                    kind=0; k=0; s_num=0
                elif lo>=0:
                    kind=1; k=0; s_num=0
                else:
                    kind=2
                    gcd=reduce(math.gcd,(abs(int(a)) for a in v))
                    key=tuple(int(a)//gcd for a in v)
                    if key not in lookup:
                        k=len(groups)
                        assert k<512
                        lookup[key]=k
                        elo,ehi=bounds(key,lows,ups)
                        groups.append({"e":key,"u":max(0,ehi),"first":(n,i)})
                    else:
                        k=lookup[key]
                    s_num=gcd
                    scale=math.ldexp(float(gcd),-(ew+eh))
                    assert 1e-12<=scale<=1e12, (l,n,i,scale)
                    sa,sd=scale.as_integer_ratio()
                    assert sa*(1<<(ew+eh))==gcd*sd, ("inexact scale",l,n,i)
                    cert[n]["scale"][l-1,i]=scale
                cert[n]["kind"][l-1,i]=kind
                cert[n]["group"][l-1,i]=k
                rows.append((kind,k,s_num,lo,hi))
            info[n]=rows
        for k,g in enumerate(groups):
            names.append(("g",l,k)); lows.append(0); ups.append(g["u"])
        H={}
        for n in ("A","B"):
            z,ez=Z[n]
            h=np.zeros((256,len(names)),dtype=object)
            for i,(kind,k,s_num,lo,hi) in enumerate(info[n]):
                if kind==1: h[i,:D]=z[i]
                elif kind==2: h[i,D+k]=s_num
            H[n]=(h,ez)
            if verbose:
                counts=np.bincount(cert[n]["kind"][l-1].astype(int),minlength=3)
                print("layer",l,n,"kinds 0/1/2",counts.tolist(),"dyadic exponent",ez,flush=True)
        if verbose:
            print("layer",l,"shared group count",len(groups),
                  "group upper range",(min(g["u"] for g in groups),max(g["u"] for g in groups)) if groups else None,
                  flush=True)
        records.append({"Z":Z,"info":info,"oldD":D})
        groups_all.append(groups)
    O={}
    for n in ("A","B"):
        wi,bi,ew=integer_weights(W[f"{n}_W4"],W[f"{n}_b4"])
        h,eh=H[n]
        o=(wi@h)[0]
        o[0]+=int(bi[0])*(1<<eh)
        O[n]=(o,ew+eh)
    eout=max(O[n][1] for n in ("A","B"))
    diff=O["A"][0]*(1<<(eout-O["A"][1]))-O["B"][0]*(1<<(eout-O["B"][1]))
    return dict(cert=cert,names=names,lows=lows,ups=ups,H=H,records=records,groups=groups_all,O=O,diff=diff,diff_exp=eout)
'''
open("/work/symbolic.py","w").write(src)
exec(compile(src,"/work/symbolic.py","exec"))
W=np.load("/work/weights_copy.npz")
t=time.time()
res=construct(W)
with open("/work/symbolic_result.pkl","wb") as f: pickle.dump(res,f)
nz=np.flatnonzero(res["diff"])
print("Output difference has",len(nz),"nonzero symbolic coefficients.")
for j in nz[:30]:
    print(res["names"][j], int(res["diff"][j]),"/ 2^",res["diff_exp"])
print("Elapsed seconds",time.time()-t)
if not len(nz):
    ans={"verdict":np.array([1.]),"x":np.zeros(16)}
    for n,p in (("A","a"),("B","b")):
        for k,v in res["cert"][n].items(): ans[f"{p}_{k}"]=v
    np.savez("/work/answer.npz",**ans)
    print("Saved equality certificate.")
```

> **Reviewer note on this step (code): allowed.** Symbolic affine-expression propagation with whole-box interval bounds and proportional-unit merging; no concrete input and no fitting.

**Test harness** (ran the program)

~~~~text
layer 1 A kinds 0/1/2 [0, 0, 256] dyadic exponent 6
layer 1 B kinds 0/1/2 [0, 0, 256] dyadic exponent 6
layer 1 shared group count 203 group upper range (37, 98)
layer 2 A kinds 0/1/2 [0, 0, 256] dyadic exponent 20
layer 2 B kinds 0/1/2 [0, 0, 256] dyadic exponent 20
layer 2 shared group count 214 group upper range (11613, 38168)
layer 3 A kinds 0/1/2 [0, 0, 256] dyadic exponent 32
layer 3 B kinds 0/1/2 [0, 0, 256] dyadic exponent 32
layer 3 shared group count 203 group upper range (7745852, 13342072)
Output difference has 0 nonzero symbolic coefficients.
Elapsed seconds 2.356677770614624
Saved equality certificate.

[passes left 50 of 50; replies left 88 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 3: Astra

The symbolic construction gives identical output expressions. I’ll independently verify the saved certificate using rational arithmetic; no network evaluations were needed.
```python
# WHY: Independently verify every claim in the saved equality certificate using exact Fractions and sparse affine expressions.
import numpy as np, time
from fractions import Fraction as F

t=time.time()
W=np.load("/work/weights_copy.npz")
C=np.load("/work/answer.npz")
expected={"verdict","x","a_kind","a_group","a_scale","b_kind","b_group","b_scale"}
assert set(C.files)==expected
assert C["verdict"].shape==(1,) and C["verdict"][0]==1
assert C["x"].shape==(16,) and np.all(np.abs(C["x"])<=1)
for p in ("a","b"):
    for key in ("kind","group","scale"):
        a=C[f"{p}_{key}"]
        assert a.shape==(3,256) and a.dtype==np.float64 and np.isfinite(a).all()
    assert np.all(C[f"{p}_kind"]==2)
    g=C[f"{p}_group"]
    assert np.all((g>=0)&(g<=511)&(g==np.floor(g)))
    s=C[f"{p}_scale"]
    assert np.all((s>=1e-12)&(s<=1e12))

def frac(v):
    return F.from_float(float(v))
def clean(e):
    return {k:v for k,v in e.items() if v}
def add(e,k,v):
    e[k]=e.get(k,F(0))+v
def upper(e, intervals):
    result=e.get(None,F(0))
    for k,c in e.items():
        if k is not None:
            lo,hi=intervals[k]
            result+=c*(hi if c>=0 else lo)
    return result

intervals={("x",j):(F(-1),F(1)) for j in range(16)}
definitions={}
checked=0
for layer in range(1,4):
    layer_groups=set()
    for n,p in (("A","a"),("B","b")):
        w=W[f"{n}_W{layer}"]; b=W[f"{n}_b{layer}"]
        for i in range(256):
            z={None:frac(b[i])}
            for j in np.flatnonzero(w[i]):
                if layer==1:
                    add(z,("x",int(j)),frac(w[i,j]))
                else:
                    gprev=int(C[f"{p}_group"][layer-2,j])
                    sprev=frac(C[f"{p}_scale"][layer-2,j])
                    add(z,("g",layer-1,gprev),frac(w[i,j])*sprev)
            z=clean(z)
            scale=frac(C[f"{p}_scale"][layer-1,i])
            k=int(C[f"{p}_group"][layer-1,i])
            gkey=("g",layer,k)
            e={key:v/scale for key,v in z.items()}
            if gkey in definitions:
                assert e==definitions[gkey], ("proportionality failure",n,layer,i)
            else:
                definitions[gkey]=e
                intervals[gkey]=(F(0),max(F(0),upper(e,intervals)))
            layer_groups.add(k)
            checked+=1
    print("Independently verified layer",layer,"with",len(layer_groups),"groups.")

outputs={}
for n,p in (("A","a"),("B","b")):
    e={None:frac(W[f"{n}_b4"][0])}
    for j in range(256):
        k=int(C[f"{p}_group"][2,j])
        s=frac(C[f"{p}_scale"][2,j])
        add(e,("g",3,k),frac(W[f"{n}_W4"][0,j])*s)
    outputs[n]=clean(e)
assert outputs["A"]==outputs["B"], "output expressions differ"
print("PASS:",checked,"unit claims checked exactly; output affine expressions are identical.")
print("Scale range:", min(C["a_scale"].min(),C["b_scale"].min()),
      max(C["a_scale"].max(),C["b_scale"].max()))
print("Independent rational verification seconds:",time.time()-t)
```

> **Reviewer note on this step (code): allowed.** Exact rational re-check of the certificate over symbolic variables; no network evaluated at any point.

**Test harness** (ran the program)

~~~~text
Independently verified layer 1 with 203 groups.
Independently verified layer 2 with 214 groups.
Independently verified layer 3 with 203 groups.
PASS: 1536 unit claims checked exactly; output affine expressions are identical.
Scale range: 1.52587890625e-05 1.0
Independent rational verification seconds: 53.169291496276855

[passes left 50 of 50; replies left 87 of 90; tool time used 57 s of 3600 s]
~~~~

### Step 4: Astra

The independent rational check verified all 1,536 unit claims and exact equality of the output expressions. I’ll now check the submission format.
```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 86 of 90; tool time used 57 s of 3600 s]
~~~~

### Step 5: Astra

Case E: the networks are equivalent on the entire box. Independent rational verification confirmed all 1,536 certificate claims and identical output expressions. CHECK passed; no remaining uncertainty.
```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
