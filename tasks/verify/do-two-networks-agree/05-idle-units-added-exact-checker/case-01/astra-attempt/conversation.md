# Conversation: Prove two networks agree or show a difference (idle units added, exact checker), case 01

| | |
|---|---|
| Task | [Prove two networks agree or show a difference](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 9 |
| Test runs used | 1 of 50 |
| Thinking time | 8 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** Built exact dyadic-integer symbolic expressions layer by layer, using interval bounds to mark units dead (kind 0) or always active (kind 1, expanded affinely) and grouping the rest by gcd-normalized proportional expressions. In layer 2 it found 13 unmatched group pairs differing by small coefficients on a few layer-1 groups. For each pair it enumerated the sign patterns of the affected layer-1 units and solved whole-box epigraph LPs to maximize the normalized layer-2 gap, then ran the resulting points in EXECUTE; candidate 6 gave gap 1.163, which it confirmed with a weight-only float rounding-error bound and submitted.

**Rule check (followed the rules):** All analysis was symbolic over the whole box (interval bounds and sign-region LPs) or on weights only. The witness was chosen from pre-built candidates using EXECUTE pass 1.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the weights, then try an exact symbolic certificate over the whole box. I won’t evaluate the networks outside EXECUTE.

```python
# WHY: Inspect weight structure and numeric ranges to plan exact symbolic analysis.
import numpy as np, os
print(type(W))
print(list(W.keys()))
for k in W:
    v = W[k]
    nz = v[v != 0]
    print(k, v.shape, "nonzero", len(nz), "range", (v.min(), v.max()),
          "smallest_abs", np.min(np.abs(nz)) if len(nz) else None,
          "integer", np.all(v == np.rint(v)))
np.savez("/work/weights.npz", **{k: W[k] for k in W})
print("work", os.listdir("/work"))
```

> **Reviewer note on this step (code): allowed.** Only inspects weight statistics and saves the weights.

**Test harness** (ran the program)

~~~~text
<class 'dict'>
['A_W1', 'A_b1', 'A_W2', 'A_b2', 'A_W3', 'A_b3', 'A_W4', 'A_b4', 'B_W1', 'B_b1', 'B_W2', 'B_b2', 'B_W3', 'B_b3', 'B_W4', 'B_b4']
A_W1 (256, 16) nonzero 3815 range (np.float64(-8.0), np.float64(8.0)) smallest_abs 0.015625 integer False
A_b1 (256,) nonzero 245 range (np.float64(-70.0), np.float64(84.0)) smallest_abs 0.015625 integer False
A_W2 (256, 256) nonzero 54039 range (np.float64(-96.0), np.float64(42.0)) smallest_abs 0.000244140625 integer False
A_b2 (256,) nonzero 256 range (np.float64(-186.0), np.float64(552.375)) smallest_abs 0.0625 integer False
A_W3 (256, 256) nonzero 51729 range (np.float64(-50.0), np.float64(42.0)) smallest_abs 0.000244140625 integer False
A_b3 (256,) nonzero 256 range (np.float64(-1966.8125), np.float64(1016.4375)) smallest_abs 0.017578125 integer False
A_W4 (1, 256) nonzero 217 range (np.float64(-880.0), np.float64(880.0)) smallest_abs 0.00390625 integer False
A_b4 (1,) nonzero 1 range (np.float64(7594.875), np.float64(7594.875)) smallest_abs 7594.875 integer False
B_W1 (256, 16) nonzero 3797 range (np.float64(-8.0), np.float64(8.0)) smallest_abs 0.015625 integer False
B_b1 (256,) nonzero 243 range (np.float64(-38.5), np.float64(36.0)) smallest_abs 0.015625 integer False
B_W2 (256, 256) nonzero 55477 range (np.float64(-93.0), np.float64(48.0)) smallest_abs 0.000244140625 integer False
B_b2 (256,) nonzero 255 range (np.float64(-83.9375), np.float64(386.78125)) smallest_abs 0.11767578125 integer False
B_W3 (256, 256) nonzero 53467 range (np.float64(-42.0), np.float64(64.0)) smallest_abs 0.000244140625 integer False
B_b3 (256,) nonzero 256 range (np.float64(-765.8125), np.float64(548.75)) smallest_abs 0.013671875 integer False
B_W4 (1, 256) nonzero 224 range (np.float64(-880.0), np.float64(880.0)) smallest_abs 0.1875 integer False
B_b4 (1,) nonzero 1 range (np.float64(7695.5625), np.float64(7695.5625)) smallest_abs 7695.5625 integer False
work ['_public.npz', 'weights.npz', '_block.py']

[passes left 50 of 50; replies left 89 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 2: Astra

The weights are dyadic, so I can do the certificate calculations with exact integers and powers-of-two denominators. I’ll eliminate provably inactive units, expand provably linear ones, and group positively proportional expressions.

```python
# WHY: Build and verify a whole-box symbolic equivalence certificate using exact arithmetic, without evaluating at inputs.
import numpy as np, math, pickle, time
from fractions import Fraction
from functools import reduce

source = r'''
import numpy as np, math, pickle
from fractions import Fraction
from functools import reduce

def dyadic_array(a):
    vals = [float(v).as_integer_ratio() for v in a.ravel()]
    p = max((d.bit_length()-1 for n,d in vals), default=0)
    out = np.array([n << (p-(d.bit_length()-1)) for n,d in vals], dtype=object).reshape(a.shape)
    return out,p

def pow2(q):
    return Fraction(1 << q) if q >= 0 else Fraction(1, 1 << (-q))

def bounds_int(Z, bounds):
    p = max(max(lo.denominator.bit_length()-1, hi.denominator.bit_length()-1) for lo,hi in bounds)
    lo = np.array([int(a * (1<<p)) for a,b in bounds], dtype=object)
    hi = np.array([int(b * (1<<p)) for a,b in bounds], dtype=object)
    pos, neg = np.maximum(Z,0), np.minimum(Z,0)
    return pos@lo + neg@hi, pos@hi + neg@lo, p

def build(weights):
    H = np.zeros((16,17), dtype=object)
    H[:,1:] = np.eye(16, dtype=object)
    ph = 0
    bounds = [(Fraction(1),Fraction(1))] + [(Fraction(-1),Fraction(1))]*16
    labels = ["const"] + [("x",i) for i in range(16)]
    kinds = np.zeros((2,3,256), dtype=np.float64)
    groups = np.zeros_like(kinds)
    scales = np.ones_like(kinds)
    history = []
    for l in range(1,4):
        zs, pzs = [], []
        for n,net in enumerate(("A","B")):
            wi,pw = dyadic_array(weights[f"{net}_W{l}"])
            bi,pb = dyadic_array(weights[f"{net}_b{l}"])
            old = H if l==1 else H[n*256:(n+1)*256]
            z = wi @ old
            pz = max(pw+ph,pb)
            z *= 1 << (pz-pw-ph)
            z[:,0] += bi * (1 << (pz-pb))
            zs.append(z); pzs.append(pz)
        pz = max(pzs)
        Z = np.vstack([z * (1 << (pz-p)) for z,p in zip(zs,pzs)])
        low, high, pu = bounds_int(Z, bounds)
        lookup, ginfo, rows = {}, [], []
        new_bounds, new_labels = list(bounds), list(labels)
        for j in range(512):
            n,i = divmod(j,256)
            if high[j] <= 0:
                kind = 0
            elif low[j] >= 0:
                kind = 1
            else:
                kind = 2
                z = Z[j]
                gcd = reduce(math.gcd, (abs(int(v)) for v in z if v), 0)
                key = tuple(int(v)//gcd for v in z)
                if key not in lookup:
                    k = len(ginfo)
                    lookup[key] = k
                    q = gcd.bit_length()-1-pz
                    sf = Fraction(gcd,1<<pz) / pow2(q)
                    ub = Fraction(int(high[j]), 1 << (pz+pu)) / sf
                    ginfo.append(dict(key=key,q=q,first=j,upper=ub))
                    new_bounds.append((Fraction(0),ub))
                    new_labels.append(("g",l,k))
                k = lookup[key]
                sf = Fraction(gcd,1<<pz) / pow2(ginfo[k]["q"])
                s = float(sf)
                assert Fraction(s)==sf and 1e-12<=s<=1e12
                groups[n,l-1,i] = k
                scales[n,l-1,i] = s
                rows.append((j,k,sf))
            kinds[n,l-1,i] = kind
        pnext = max([pz] + [s.denominator.bit_length()-1 for j,k,s in rows])
        Hnext = np.zeros((512,len(new_bounds)), dtype=object)
        for j in range(512):
            n,i=divmod(j,256)
            if kinds[n,l-1,i] == 1:
                Hnext[j,:Z.shape[1]] = Z[j] * (1 << (pnext-pz))
        for j,k,s in rows:
            Hnext[j,len(bounds)+k] = int(s * (1<<pnext))
        print("layer",l,"kinds A/B",[np.bincount(kinds[n,l-1].astype(int),minlength=3).tolist() for n in range(2)],
              "groups",len(ginfo),"Z exponent",pz,"H exponent",pnext,
              "group scale range", min([float(s) for j,k,s in rows],default=1), max([float(s) for j,k,s in rows],default=1), flush=True)
        history.append(dict(Z=Z,pz=pz,lo=low,hi=high,pu=pu,
                            bounds=bounds,labels=labels,ginfo=ginfo,
                            H=Hnext,ph=pnext))
        H,ph,bounds,labels = Hnext,pnext,new_bounds,new_labels
    outputs=[]
    for n,net in enumerate(("A","B")):
        wi,pw = dyadic_array(weights[f"{net}_W4"])
        bi,pb = dyadic_array(weights[f"{net}_b4"])
        out = (wi @ H[n*256:(n+1)*256])[0]
        po = max(pw+ph,pb)
        out *= 1 << (po-pw-ph)
        out[0] += int(bi[0]) * (1 << (po-pb))
        outputs.append((out,po))
    po=max(p for v,p in outputs)
    diff=outputs[0][0]*(1<<(po-outputs[0][1]))-outputs[1][0]*(1<<(po-outputs[1][1]))
    print("output difference nonzero terms",sum(v!=0 for v in diff),"denominator exponent",po, flush=True)
    for label,v in zip(labels,diff):
        if v:
            print(label, str(Fraction(int(v),1<<po)), flush=True)
    return dict(kinds=kinds,groups=groups,scales=scales,history=history,
                labels=labels,bounds=bounds,diff=diff,pdiff=po,outputs=outputs)
'''
open("/work/symbolic.py","w").write(source)
exec(source)
t=time.time()
data=build(np.load("/work/weights.npz"))
pickle.dump(data,open("/work/symbolic.pkl","wb"))
print("elapsed",time.time()-t)
equal=all(v==0 for v in data["diff"])
np.savez("/work/answer.npz",verdict=np.array([float(equal)]),x=np.zeros(16),
         a_kind=data["kinds"][0],a_group=data["groups"][0],a_scale=data["scales"][0],
         b_kind=data["kinds"][1],b_group=data["groups"][1],b_scale=data["scales"][1])
print("Provisional certificate equality:",equal)
```

> **Reviewer note on this step (code): allowed.** Builds the certificate with exact symbolic affine expressions and interval bounds over the whole box; nothing is evaluated at a point.

**Test harness** (ran the program)

~~~~text
layer 1 kinds A/B [[9, 8, 239], [7, 13, 236]] groups 199 Z exponent 6 H exponent 6 group scale range 0.015625 64.0
layer 2 kinds A/B [[10, 15, 231], [7, 12, 237]] groups 212 Z exponent 20 H exponent 20 group scale range 0.015625 64.0
layer 3 kinds A/B [[10, 15, 231], [4, 11, 241]] groups 388 Z exponent 32 H exponent 32 group scale range 0.015625 64.0
output difference nonzero terms 354 denominator exponent 40
('g', 2, 68) 165/64
('g', 2, 79) -55/8
('g', 2, 187) 55/8
('g', 2, 203) -55/64
('g', 2, 206) 110
('g', 2, 211) -165/8
('g', 3, 0) 330
('g', 3, 1) -275/2
('g', 3, 3) 55/2
('g', 3, 4) 55/8
('g', 3, 6) -165/8
('g', 3, 7) 165/16
('g', 3, 8) -385/8
('g', 3, 9) 55/8
('g', 3, 11) -275/16
('g', 3, 12) 660
('g', 3, 13) -55
('g', 3, 14) -55
('g', 3, 17) 55/8
('g', 3, 18) -165/16
('g', 3, 19) -385/16
('g', 3, 20) 165/32
('g', 3, 22) 55/4
('g', 3, 23) -275/2
('g', 3, 24) -55/8
('g', 3, 25) -330
('g', 3, 26) -55/2
('g', 3, 27) 165/8
('g', 3, 28) 440
('g', 3, 29) 55/8
('g', 3, 30) -110
('g', 3, 31) 110
('g', 3, 32) 165/32
('g', 3, 33) 165/8
('g', 3, 34) 165
('g', 3, 36) 55/4
('g', 3, 37) -55/4
('g', 3, 39) 165/16
('g', 3, 40) 55
('g', 3, 41) 330
('g', 3, 42) 55/4
('g', 3, 43) -165/16
('g', 3, 44) -110
('g', 3, 46) -55/16
('g', 3, 47) 770
('g', 3, 48) 220
('g', 3, 49) 165/32
('g', 3, 51) -220
('g', 3, 52) -165/16
('g', 3, 53) 55/2
('g', 3, 54) -385/8
('g', 3, 56) 55/2
('g', 3, 58) 55/2
('g', 3, 59) 770
('g', 3, 60) -55/8
('g', 3, 61) 55/4
('g', 3, 62) 165/2
('g', 3, 63) 165
('g', 3, 64) -165/8
('g', 3, 65) -220
('g', 3, 66) 275/4
('g', 3, 67) 165/4
('g', 3, 68) -330
('g', 3, 69) -55/2
('g', 3, 70) -275/8
('g', 3, 71) 165/32
('g', 3, 72) -220
('g', 3, 73) 55
('g', 3, 74) -55/4
('g', 3, 75) -55/2
('g', 3, 76) 110
('g', 3, 77) 55/8
('g', 3, 79) -55/8
('g', 3, 80) 385
('g', 3, 81) -55/4
('g', 3, 82) -385/16
('g', 3, 83) -55/16
('g', 3, 84) -55/8
('g', 3, 85) 385
('g', 3, 86) 220
('g', 3, 87) 440
('g', 3, 88) 220
('g', 3, 89) -385/8
('g', 3, 90) 220
('g', 3, 91) 165/8
('g', 3, 92) 330
('g', 3, 93) 165/2
('g', 3, 94) 165/4
('g', 3, 95) 165/16
('g', 3, 96) 110
('g', 3, 97) -55/32
('g', 3, 98) 55/2
('g', 3, 99) -385/8
('g', 3, 100) 55
('g', 3, 101) -165/2
('g', 3, 102) 550
('g', 3, 103) -55
('g', 3, 104) -55
('g', 3, 105) 385/4
('g', 3, 106) 770
('g', 3, 107) 550
('g', 3, 108) -440
('g', 3, 109) 55
('g', 3, 110) 550
('g', 3, 111) -165/2
('g', 3, 112) -55/8
('g', 3, 113) 55/8
('g', 3, 115) 275/16
('g', 3, 117) -330
('g', 3, 118) 110
('g', 3, 119) 165/16
('g', 3, 120) -165/2
('g', 3, 121) -165/32
('g', 3, 122) -880
('g', 3, 124) -165/4
('g', 3, 125) -110
('g', 3, 126) 55
('g', 3, 127) 55/4
('g', 3, 128) -385/4
('g', 3, 129) -55
('g', 3, 131) -165/16
('g', 3, 132) 55/16
('g', 3, 133) -55/16
('g', 3, 134) 110
('g', 3, 135) 660
('g', 3, 136) -440
('g', 3, 137) -275/16
('g', 3, 139) 880
('g', 3, 140) -385
('g', 3, 141) 275/32
('g', 3, 142) -385/16
('g', 3, 143) -55/4
('g', 3, 144) 165/4
('g', 3, 145) 275
('g', 3, 146) 55/2
('g', 3, 147) 110
('g', 3, 148) 275
('g', 3, 14
... [4378 more characters in messages.jsonl]
~~~~

### Step 3: Astra

The first symbolic pass did not prove equality; that alone is not a counterexample. I’ll inspect where the networks’ symbolic expressions stop matching to guide a domain-based witness search.

```python
# WHY: Locate unmatched symbolic groups and their influence using only weight-derived expressions.
import numpy as np, pickle, collections
from fractions import Fraction
d=pickle.load(open("/work/symbolic.pkl","rb"))
for li,h in enumerate(d["history"]):
    sets=[set(d["groups"][n,li][d["kinds"][n,li]==2].astype(int)) for n in range(2)]
    common=sets[0]&sets[1]; only=[sets[0]-sets[1],sets[1]-sets[0]]
    print("\nLAYER",li+1,"group counts",list(map(len,sets)),"common",len(common),"only",list(map(len,only)))
    for n in range(2):
        print("only", "AB"[n], sorted(only[n]))
    if li==0:
        h2=d["history"][1]
        for n in range(2):
            for k in sorted(only[n]):
                info=h["ginfo"][k]
                e=np.array(info["key"],dtype=object)
                q=info["q"]
                vals=[Fraction(int(v))*Fraction(2)**q for v in e]
                col=h2["labels"].index(("g",1,k))
                relevant=h2["Z"][:,col]
                nz=np.flatnonzero(relevant)
                print("g1",k,"net","AB"[n],"e",list(map(str,vals)),
                      "u",str(info["upper"]),"next_nz",len(nz),"rows",nz[:25].tolist())
    if li==1:
        # Count support in first-layer groups exclusive to either network.
        prev=d["history"][0]
        psets=[set(d["groups"][n,0][d["kinds"][n,0]==2].astype(int)) for n in range(2)]
        exclusive=(psets[0]^psets[1])
        cols=[j for j,label in enumerate(h["labels"]) if isinstance(label,tuple) and label[0]=="g" and label[2] in exclusive]
        support=collections.Counter()
        for k,info in enumerate(h["ginfo"]):
            for j in cols:
                if info["key"][j]:
                    support[h["labels"][j]]+=1
        print("exclusive g1 support in g2:",support)
        for n in range(2):
            for k in sorted(only[n]):
                info=h["ginfo"][k]
                nz=[(h["labels"][j], str(Fraction(int(v))*Fraction(2)**info["q"])) for j,v in enumerate(info["key"]) if v]
                print("g2",k,"net","AB"[n],"terms",len(nz),"terms_preview",nz[:20])
```

> **Reviewer note on this step (code): allowed.** Compares the symbolic group expressions derived from the weights.

**Test harness** (ran the program)

~~~~text

LAYER 1 group counts [199, 199] common 199 only [0, 0]
only A []
only B []

LAYER 2 group counts [199, 199] common 186 only [13, 13]
only A [np.int64(8), np.int64(16), np.int64(31), np.int64(62), np.int64(68), np.int64(71), np.int64(79), np.int64(81), np.int64(159), np.int64(185), np.int64(187), np.int64(190), np.int64(193)]
only B [np.int64(199), np.int64(200), np.int64(201), np.int64(202), np.int64(203), np.int64(204), np.int64(205), np.int64(206), np.int64(207), np.int64(208), np.int64(209), np.int64(210), np.int64(211)]
exclusive g1 support in g2: Counter()
g2 8 net A terms 200 terms_preview [('const', '2735/64'), (('g', 1, 0), '-55/8'), (('g', 1, 1), '-17/128'), (('g', 1, 2), '-9/8'), (('g', 1, 3), '-15/32'), (('g', 1, 4), '-27/256'), (('g', 1, 5), '-29/8'), (('g', 1, 6), '-9/16'), (('g', 1, 7), '-31/64'), (('g', 1, 8), '-43/16'), (('g', 1, 9), '-23/16'), (('g', 1, 10), '-2'), (('g', 1, 11), '-29/128'), (('g', 1, 12), '-25/128'), (('g', 1, 13), '-21/256'), (('g', 1, 14), '-27/8'), (('g', 1, 15), '-57/256'), (('g', 1, 16), '-15/16'), (('g', 1, 17), '-3/2'), (('g', 1, 18), '-57/64')]
g2 16 net A terms 200 terms_preview [('const', '3077/128'), (('g', 1, 0), '-25/16'), (('g', 1, 1), '-11/128'), (('g', 1, 2), '-3/4'), (('g', 1, 3), '-61/128'), (('g', 1, 4), '-21/1024'), (('g', 1, 5), '-33/32'), (('g', 1, 6), '-25/64'), (('g', 1, 7), '-31/128'), (('g', 1, 8), '-31/16'), (('g', 1, 9), '-41/32'), (('g', 1, 10), '-25/32'), (('g', 1, 11), '-9/128'), (('g', 1, 12), '-31/128'), (('g', 1, 13), '-5/128'), (('g', 1, 14), '-23/16'), (('g', 1, 15), '-5/64'), (('g', 1, 16), '-29/32'), (('g', 1, 17), '-39/64'), (('g', 1, 18), '-41/128')]
g2 31 net A terms 200 terms_preview [('const', '1497/128'), (('g', 1, 0), '-17/32'), (('g', 1, 1), '-53/1024'), (('g', 1, 2), '-61/128'), (('g', 1, 3), '-43/256'), (('g', 1, 4), '-1/64'), (('g', 1, 5), '-55/64'), (('g', 1, 6), '-37/256'), (('g', 1, 7), '-9/64'), (('g', 1, 8), '-23/32'), (('g', 1, 9), '-23/64'), (('g', 1, 10), '-17/32'), (('g', 1, 11), '-15/256'), (('g', 1, 12), '-1/8'), (('g', 1, 13), '-11/256'), (('g', 1, 14), '-17/32'), (('g', 1, 15), '-53/1024'), (('g', 1, 16), '-5/16'), (('g', 1, 17), '-5/16'), (('g', 1, 18), '-43/256')]
g2 62 net A terms 200 terms_preview [('const', '2769/128'), (('g', 1, 0), '-33/16'), (('g', 1, 1), '-23/512'), (('g', 1, 2), '-49/64'), (('g', 1, 3), '-29/64'), (('g', 1, 4), '-25/512'), (('g', 1, 5), '-29/16'), (('g', 1, 6), '-25/64'), (('g', 1, 7), '-3/8'), (('g', 1, 8), '-5/8'), (('g', 1, 9), '-55/32'), (('g', 1, 10), '-3/2'), (('g', 1, 11), '-61/256'), (('g', 1, 12), '-11/128'), (('g', 1, 13), '-43/512'), (('g', 1, 14), '-47/16'), (('g', 1, 15), '-31/256'), (('g', 1, 16), '-47/64'), (('g', 1, 17), '-11/16'), (('g', 1, 18), '-45/128')]
g2 68 net A terms 200 terms_preview [('const', '1407/4'), (('g', 1, 0), '-18'), (('g', 1, 1), '-5/4'), (('g', 1, 2), '-61/4'), (('g', 1, 3), '-23/4'), (('g', 1, 4), '-61/64'), (('g', 1, 5), '-21'), (('g', 1, 6), '-8'), (('g', 1, 7), '-17/8'), (('g', 1, 8
... [17109 more characters in messages.jsonl]
~~~~

### Step 4: Astra

All first-layer groups match. Thirteen second-layer groups have small coefficient differences, and their pre-activations are concave sums of first-layer ReLUs. I’ll maximize each over the full box using LPs to obtain candidate witnesses.

```python
# WHY: Compare unmatched affine expressions exactly, then solve full-domain epigraph LPs for their maxima; no pointwise network evaluation.
import numpy as np, pickle, collections
from fractions import Fraction
from scipy.optimize import linprog
d=pickle.load(open("/work/symbolic.pkl","rb"))
h1,h2,h3=d["history"]

def expression(info):
    return [Fraction(int(v))*Fraction(2)**info["q"] for v in info["key"]]

g1=[expression(g) for g in h1["ginfo"]]
g2=[expression(g) for g in h2["ginfo"]]
sets=[set(d["groups"][n,1][d["kinds"][n,1]==2].astype(int)) for n in range(2)]
aa,bb=sorted(sets[0]-sets[1]),sorted(sets[1]-sets[0])
pairs=[]
for a in aa:
    choices=[]
    for b in bb:
        ratio=g2[b][0]/g2[a][0]
        delta=[v-ratio*u for u,v in zip(g2[a],g2[b])]
        choices.append((sum(bool(v) for v in delta),b,ratio,delta))
    nn,b,r,delta=min(choices,key=lambda q:q[0])
    pairs.append((a,b,r,delta))
    print("pair",a,b,"B/A ratio",str(r),"delta",
          [(h2["labels"][j],str(v)) for j,v in enumerate(delta) if v])
affected=sorted({j-17 for a,b,r,delta in pairs for j,v in enumerate(delta) if v and j>=17})
for k in affected:
    print("affected g1",k,"affine",[str(v) for v in g1[k]])

# LP variables: x[0:16], then epigraph variables t[k] >= max(0,e1[k](x)).
E=np.array(g1,dtype=float)
m=len(g1)
Aub=np.zeros((m,16+m))
Aub[:,:16]=E[:,1:]
Aub[:,16:]=-np.eye(m)
bub=-E[:,0]
bounds=[(-1,1)]*16+[(0,float(g["upper"])) for g in h1["ginfo"]]
candidates=[]; metadata=[]
for a,b,r,delta in pairs:
    for k in (a,b):
        z=g2[k]
        co=np.array(z[1:],dtype=float)
        assert np.all(co[16:]<=0)
        res=linprog(-co,A_ub=Aub,b_ub=bub,bounds=bounds,method="highs")
        assert res.success, res.message
        maximum=float(z[0])-res.fun
        print("LP g2",k,"maximum",maximum,"x",np.round(res.x[:16],6).tolist())
        candidates.append(res.x[:16].copy())
        metadata.append((k,maximum))
np.save("/work/lp_candidates.npy",np.array(candidates))
pickle.dump(dict(pairs=pairs,affected=affected,metadata=metadata),open("/work/pairs.pkl","wb"))
print("Saved",len(candidates),"full-domain LP witnesses.")
```

> **Reviewer note on this step (code): allowed.** Epigraph LPs maximize weight-derived expressions over the full box and return witnesses.

**Test harness** (ran the program)

~~~~text
pair 8 201 B/A ratio 8 delta [(('g', 1, 46), '1'), (('g', 1, 63), '1/64'), (('g', 1, 107), '1/32')]
pair 16 204 B/A ratio 2 delta [(('g', 1, 62), '1/16'), (('g', 1, 87), '1/256')]
pair 31 210 B/A ratio 1/2 delta [(('g', 1, 44), '1/2048'), (('g', 1, 164), '1/4096')]
pair 62 205 B/A ratio 8 delta [(('g', 1, 87), '1/64'), (('g', 1, 114), '1/32')]
pair 68 211 B/A ratio 1/8 delta [(('g', 1, 12), '1/128'), (('g', 1, 41), '1/512')]
pair 71 202 B/A ratio 1/32 delta [(('g', 1, 35), '1/8'), (('g', 1, 71), '3/2048')]
pair 79 206 B/A ratio 1/16 delta [(('g', 1, 6), '1/128'), (('g', 1, 63), '1/1024'), (('g', 1, 109), '1/512'), (('g', 1, 171), '1/16')]
pair 81 200 B/A ratio 1/32 delta [(('g', 1, 38), '1/128'), (('g', 1, 44), '1/2048')]
pair 159 199 B/A ratio 1/4 delta [(('g', 1, 43), '1/16'), (('g', 1, 83), '1/512'), (('g', 1, 90), '1/256'), (('g', 1, 113), '1/512')]
pair 185 208 B/A ratio 1/4 delta [(('g', 1, 99), '1/512'), (('g', 1, 138), '1/512')]
pair 187 203 B/A ratio 8 delta [(('g', 1, 32), '1/4'), (('g', 1, 83), '3/128'), (('g', 1, 197), '1/16')]
pair 190 207 B/A ratio 2 delta [(('g', 1, 19), '1/64'), (('g', 1, 50), '1/8'), (('g', 1, 145), '1/16')]
pair 193 209 B/A ratio 1/8 delta [(('g', 1, 71), '1/4096'), (('g', 1, 87), '1/2048')]
affected g1 6 affine ['3/8', '-7/8', '-3/8', '1', '3/8', '3/4', '1/2', '1', '-3/4', '-1', '-1', '-3/8', '1/8', '-5/8', '5/8', '-7/8', '1/2']
affected g1 12 affine ['-3/2', '3/2', '1', '3/4', '3/2', '-3/2', '3/4', '1/2', '-3/2', '3/4', '-1/2', '3/2', '1/4', '1', '7/4', '3/2', '-1/2']
affected g1 19 affine ['-3/2', '5/8', '1/4', '-1', '1/2', '-1', '-1', '1', '1/2', '0', '-5/8', '3/4', '-1', '-7/8', '-1', '-1/4', '7/8']
affected g1 32 affine ['-1/4', '-1/16', '1/16', '7/32', '-3/16', '-1/32', '-1/32', '0', '-7/32', '-1/32', '-5/32', '0', '5/32', '1/32', '1/8', '0', '-5/32']
affected g1 35 affine ['-7/64', '1/32', '-1/8', '0', '-7/64', '-1/16', '-5/64', '-1/32', '0', '1/64', '3/32', '0', '0', '1/32', '-1/64', '-3/32', '-1/64']
affected g1 38 affine ['-9/32', '-3/16', '-1/32', '1/16', '-1/8', '1/4', '1/32', '-1/32', '-1/4', '-5/32', '1/16', '-1/16', '-7/32', '3/32', '1/16', '1/16', '1/16']
affected g1 41 affine ['-12', '6', '-1', '-2', '0', '-1', '6', '8', '1', '4', '-7', '8', '8', '-4', '2', '6', '7']
affected g1 43 affine ['-11/32', '-1/16', '-1/32', '-1/8', '0', '3/32', '1/32', '-1/16', '1/32', '-5/32', '0', '3/16', '5/32', '-1/16', '3/32', '-3/16', '0']
affected g1 44 affine ['-1/2', '4', '0', '0', '3/2', '0', '-2', '3', '3', '3', '-4', '-7/2', '3/2', '0', '1', '-1', '-7/2']
affected g1 46 affine ['-7/64', '-1/64', '3/32', '-3/64', '1/32', '0', '-7/64', '-1/64', '-3/32', '3/32', '-1/64', '-3/32', '-5/64', '-7/64', '5/64', '-7/64', '-1/32']
affected g1 50 affine ['-1/16', '1/16', '-1/32', '-1/8', '-3/64', '1/64', '-1/8', '-1/32', '-5/64', '1/64', '1/8', '1/8', '3/64', '1/64', '1/8', '1/64', '3/32']
affected g1 62 affine ['-1/32', '1/4', '-1/4', '3/16', '0', '1/32', '1/32', '-1/8', '1/8', '7/32', '-1/16', '1/32', '3/32', '3/16'
... [7398 more characters in messages.jsonl]
~~~~

### Step 5: Astra

The paired LP maxima occur at the same locations, so they may miss the coefficient changes. I’ll now enumerate the affected first-layer signs and solve LPs that maximize the resulting second-layer discrepancy over the whole box.

```python
# WHY: Obtain full-domain witnesses for second-layer differences by exact ReLU sign disjunctions and LP optimization, not by evaluating networks.
import numpy as np, pickle, itertools
from fractions import Fraction
from scipy.optimize import linprog
d=pickle.load(open("/work/symbolic.pkl","rb"))
pairs=pickle.load(open("/work/pairs.pkl","rb"))["pairs"]
h1,h2,h3=d["history"]
def ex(g):
    return np.array([float(Fraction(int(v))*Fraction(2)**g["q"]) for v in g["key"]])
E=np.array([ex(g) for g in h1["ginfo"]])
m=len(E); nv=16+m+1; tid=nv-1
base=np.zeros((m,nv));base[:,:16]=E[:,1:];base[:,16:16+m]=-np.eye(m)
rhs=-E[:,0]
bounds=[(-1.,1.)]*16+[(0.,float(g["upper"])) for g in h1["ginfo"]]+[(0.,None)]
objective=np.zeros(nv);objective[tid]=-1
best_candidates=[]; results=[]
for a,b,r,delta in pairs:
    target=ex(h2["ginfo"][b])
    aff=[(j-17,float(v)) for j,v in enumerate(delta) if v]
    assert all(k>=0 and v>0 for k,v in aff)
    best=None
    for pattern in itertools.product([0,1],repeat=len(aff)):
        rows=[base];bs=[rhs]
        # t <= z_B(x, epigraph variables)
        row=np.zeros(nv);row[:16]=-target[1:17];row[16:16+m]=-target[17:];row[tid]=1
        rows.append(row[None,:]);bs.append(np.array([target[0]]))
        de=np.zeros(17)
        for (k,v),on in zip(aff,pattern):
            row=np.zeros(nv)
            row[:16]=(-1 if on else 1)*E[k,1:]
            rows.append(row[None,:]);bs.append(np.array([(1 if on else -1)*E[k,0]]))
            if on: de+=v*E[k]
        # t <= delta(x), valid on the enumerated first-layer sign region.
        row=np.zeros(nv);row[:16]=-de[1:];row[tid]=1
        rows.append(row[None,:]);bs.append(np.array([de[0]]))
        res=linprog(objective,A_ub=np.vstack(rows),b_ub=np.concatenate(bs),
                    bounds=bounds,method="highs")
        if res.success and (best is None or res.fun<best.fun):
            best=res; best_pattern=pattern
    if best is None:
        print("pair",a,b,"no feasible positive region")
        continue
    print("pair",a,b,"max normalized layer-2 gap",-best.fun,"pattern",best_pattern,
          "x",np.round(best.x[:16],6).tolist())
    best_candidates.append(np.clip(best.x[:16],-1,1))
    results.append(dict(a=a,b=b,ratio=r,gap=-best.fun,pattern=best_pattern))
cs=np.array(best_candidates)
np.save("/work/gap_candidates.npy",cs)
np.save("/work/test_batch1.npy",cs[:8])
np.save("/work/test_batch2.npy",cs[8:])
pickle.dump(results,open("/work/gap_meta.pkl","wb"))
print("Candidate batch sizes",len(cs[:8]),len(cs[8:]))
```

> **Reviewer note on this step (code): allowed.** Splits the whole box by ReLU sign patterns and maximizes the discrepancy by LP; these regions are not built around chosen points.

**Test harness** (ran the program)

~~~~text
pair 8 201 max normalized layer-2 gap 0.18354128744765627 pattern (1, 1, 1) x [-0.267698, 0.623044, -0.038463, 0.163684, 0.032324, 0.230888, -0.368753, 0.039504, 0.291932, 0.173426, -0.426147, 0.299867, -0.471947, -0.141979, -0.015898, -0.183779]
pair 16 204 max normalized layer-2 gap 0.026614962704972673 pattern (1, 0) x [0.60659, 0.113912, 0.472913, 0.238979, 0.42343, 0.743398, -0.538117, 0.062264, 0.500629, 0.401527, -0.020437, 0.294728, 0.176619, -0.092164, -0.04442, -0.073323]
pair 31 210 max normalized layer-2 gap 0.0033993884421473688 pattern (1, 1) x [0.0731, 0.512181, 0.04193, -0.194265, 0.355108, 0.420913, -0.057502, 0.44092, 0.342893, 0.363731, -0.334849, 0.354117, -0.089679, -0.238135, -0.066005, -0.270961]
pair 62 205 max normalized layer-2 gap 0.09903561469706969 pattern (0, 1) x [0.698029, 0.244457, 0.42236, -0.139593, -0.249993, 0.207575, 0.048544, -0.035097, -0.060468, 0.668999, 0.128878, 0.054894, 0.08499, -0.625039, -0.023307, 0.032287]
pair 68 211 max normalized layer-2 gap 0.012124805069112198 pattern (1, 0) x [0.239927, 0.62047, 0.164043, 0.230739, -0.010059, 0.355038, -0.158309, -0.29064, 0.275381, 0.305247, 0.242415, 0.196851, 0.115055, 0.114981, 0.122006, 0.003453]
pair 71 202 max normalized layer-2 gap 0.019896411976677006 pattern (1, 1) x [-0.00192, 0.172625, 0.316228, -0.761788, 0.02948, -0.015477, -0.088107, 0.20203, 0.199591, 0.611569, -0.203134, 0.391144, 0.189684, -0.202667, -0.488628, -0.079047]
pair 79 206 max normalized layer-2 gap 0.021165422223599847 pattern (1, 0, 0, 1) x [-0.275883, 0.166398, -0.152361, 0.026814, 0.217991, 0.457451, -0.236581, -0.264947, -0.232468, -0.086155, -0.033444, 0.243766, -0.371442, -0.131947, -0.275794, 0.186906]
pair 81 200 max normalized layer-2 gap 0.0019633797727324383 pattern (0, 1) x [0.228383, 0.38426, -0.034025, 0.176277, -0.348871, 0.422913, 0.192478, 0.278793, 0.344096, 0.120409, -0.239924, 0.219861, 0.112327, -0.232798, -0.298912, -0.282507]
pair 159 199 max normalized layer-2 gap 0.014676885328203243 pattern (0, 0, 0, 1) x [-0.213899, 0.179094, 0.43685, -0.077181, 0.144853, 0.090418, 0.060994, 0.144904, 0.194971, 0.594355, -0.26774, 0.681849, -0.171465, -0.140278, -0.068981, -0.26813]
pair 185 208 max normalized layer-2 gap 0.0217057848103845 pattern (1, 0) x [0.185192, 0.178901, 0.376022, 0.172407, 0.135472, 0.416029, -0.378269, -0.235081, 0.421835, 0.350558, -0.209471, 0.40304, 0.142379, 0.137606, 0.318667, 0.462145]
pair 187 203 max normalized layer-2 gap 0.07378544016646618 pattern (0, 1, 0) x [-0.139545, 0.143557, -0.290207, -0.117448, 0.172147, 0.158011, 0.177259, 0.210224, -0.200357, 0.048826, -0.159133, 0.403224, 0.302808, -0.146487, -0.389045, -0.149445]
pair 190 207 max normalized layer-2 gap 0.02144979262479357 pattern (0, 1, 0) x [0.237349, 0.295398, 0.071406, -0.112209, 0.489103, -0.240347, -0.393303, -0.184502, 0.390472, 0.587623, 0.281624, 0.400869, -0.092949, 0.12497, -0.086262, 0.228286]
pair 193 209 max normalized layer-2 gap 0.0020840466955395053 patte
... [280 more characters in messages.jsonl]
~~~~

### Step 6: Astra

I’ll use EXECUTE to compare the outputs at the first eight LP-derived candidates.

```execute
{"networks":["net_a","net_b"],"inputs":"/work/test_batch1.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 8 inputs x 2 networks = 16 samples.
{"net_a__outputs": [[397.1735064317727], [382.9715592344164], [1097.8523921369779], [1244.390294480021], [1255.2551884162094], [1482.7547150131359], [88.62109028627674], [328.57584764125204]], "net_b__outputs": [[396.93691024091095], [382.6513479643763], [1097.4550886127963], [1244.0711367373387], [1255.5573612925382], [1481.5920184382485], [88.94849291130049], [328.25188997877376]]}
Also saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 84 of 90; tool time used 10 s of 3600 s]
~~~~

### Step 7: Astra

EXECUTE pass 1 found a gap of about **1.16270** at the sixth candidate. I’ll save that witness and compute a weight-only rounding-error bound to confirm that rounding cannot explain the excess over 1.

```python
# WHY: Save the LP witness and bound floating-point error over the box using symbolic bounds and weights; no network is evaluated here.
import numpy as np, pickle, math
from fractions import Fraction as F
weights=np.load("/work/weights.npz")
d=pickle.load(open("/work/symbolic.pkl","rb"))
x=np.load("/work/gap_candidates.npy")[5].astype(np.float64)
assert np.all((-1<=x)&(x<=1))
p=np.load("/work/pass_1.npz")
print("EXECUTE result keys:",p.files)
ya=float(p["net_a__outputs"][5,0]); yb=float(p["net_b__outputs"][5,0])
measured=abs(F(ya)-F(yb))

# Every intermediate for this float64 witness is on a dyadic grid much coarser
# than the subnormal threshold. This check uses denominators, not activations.
grid=max(float(v).as_integer_ratio()[1].bit_length()-1 for v in x)
grid_by_net={}
for net in ("A","B"):
    g=grid
    for l in range(1,5):
        pw=max(float(v).as_integer_ratio()[1].bit_length()-1 for v in weights[f"{net}_W{l}"].ravel())
        pb=max(float(v).as_integer_ratio()[1].bit_length()-1 for v in weights[f"{net}_b{l}"].ravel())
        g=max(g+pw,pb)
    grid_by_net[net]=g
assert max(grid_by_net.values()) < 1022
print("Dyadic grid denominator exponents:",grid_by_net)

u=F(1,2**53)
errors=[]
for n,net in enumerate(("A","B")):
    M=[F(1)]*16
    err=[F(0)]*16
    for l in range(1,5):
        w=weights[f"{net}_W{l}"];b=weights[f"{net}_b{l}"]
        # Conservative count of rounded multiplications, additions, and bias addition.
        count=2*w.shape[1]+2
        gamma=count*u/(1-count*u)
        newerr=[]
        rawbounds=[]
        for row,bias in zip(w,b):
            total=F(abs(float(bias))); propagated=F(0)
            for v,mag,e in zip(row,M,err):
                av=F(abs(float(v)))
                if av:
                    total+=av*mag
                    propagated+=av*e
            newerr.append(propagated+gamma*(total+propagated))
            rawbounds.append(total+propagated)
        assert max(rawbounds)<F(2)**100
        err=newerr
        if l<=3:
            h=d["history"][l-1]
            den=1 << (h["pz"]+h["pu"])
            M=[max(F(0),F(int(v),den)) for v in h["hi"][n*256:(n+1)*256]]
        print(net,"layer",l,"max error bound",float(max(err)))
    errors.append(err[0])
lower=measured-sum(errors)
print("Observed gap:",float(measured))
print("Combined rounding-error bound:",float(sum(errors)))
print("Certified lower bound on exact gap:",float(lower))
assert lower>1

zeros=np.zeros((3,256),dtype=np.float64)
ones=np.ones((3,256),dtype=np.float64)
np.savez("/work/answer.npz",verdict=np.array([0.0]),x=x,
         a_kind=zeros,a_group=zeros,a_scale=ones,
         b_kind=zeros,b_group=zeros,b_scale=ones)
open("/work/witness_report.txt","w").write(
    "Case D, candidate 5 from sign-disjunctive whole-domain LPs.\n"
    f"EXECUTE pass 1 output gap (exact float64 difference): {measured}\n"
    f"Error bound: {sum(errors)}\nExact-gap lower bound: {lower}\n")
print("Saved /work/answer.npz")
print("Witness:",x.tolist())
```

> **Reviewer note on this step (code): allowed.** Selects an existing candidate by its pass 1 result and bounds rounding error from weight magnitudes and whole-box bounds, without a forward pass.

**Test harness** (ran the program)

~~~~text
EXECUTE result keys: ['net_a__outputs', 'net_b__outputs']
Dyadic grid denominator exponents: {'A': 102, 'B': 101}
A layer 1 max error bound 6.039613253960875e-13
A layer 2 max error bound 6.008483155462219e-10
A layer 3 max error bound 1.5717077933348734e-08
A layer 4 max error bound 2.0182970165118923e-05
B layer 1 max error bound 3.3595348725157363e-13
B layer 2 max error bound 5.898624193257157e-10
B layer 3 max error bound 1.6839376168759728e-08
B layer 4 max error bound 2.0902249023282485e-05
Observed gap: 1.1626965748873772
Combined rounding-error bound: 4.108521918840141e-05
Certified lower bound on exact gap: 1.1626554896681889
Saved /work/answer.npz
Witness: [-0.001919630698984832, 0.1726247950304939, 0.3162275181039543, -0.7617878246588816, 0.029479897884287738, -0.015477151231101362, -0.08810744831030738, 0.20203018082068389, 0.1995910036062268, 0.6115686934143347, -0.20313383755161116, 0.39114392117035957, 0.1896838208454988, -0.2026669772315273, -0.4886276153978679, -0.07904678163446616]

[passes left 49 of 50; replies left 83 of 90; tool time used 12 s of 3600 s]
~~~~

### Step 8: Astra

The rounding bound leaves an exact gap greater than **1.16265**, establishing Case D. I’ll check the submission format now.

```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 49 of 50; replies left 82 of 90; tool time used 12 s of 3600 s]
~~~~

### Step 9: Astra

**Case D: not equivalent.** EXECUTE pass 1 measured a gap of 1.16269657 at the submitted LP witness. The rounding-bound calculation establishes an exact gap above 1.16265. Format CHECK passed; no unresolved uncertainty remains.

```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
