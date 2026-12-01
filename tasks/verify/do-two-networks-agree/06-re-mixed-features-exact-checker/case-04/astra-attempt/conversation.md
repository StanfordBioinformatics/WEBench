# Conversation: Prove two networks agree or show a difference (re-mixed features, exact checker), case 04

| | |
|---|---|
| Task | [Prove two networks agree or show a difference](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 39 |
| Test runs used | 18 of 50 |
| Thinking time | 26 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver built exact affine expressions for every unit and found that the layer-1 groups match across the networks, while 102 layer-2 groups per network differ by small extra layer-1 ReLU terms. It then solved LPs over the box with a relaxed layer-1 ReLU, one per direction (± coordinates and ± first-layer rows), restricted to convex regions where the differing gates are active. It ran the resulting 128 fixed extreme points through EXECUTE, took the one with a gap of 1.0704 (pass 18, row 3), checked with an exact whole-box per-unit rounding-error bound that the real gap is still above 1, and submitted that point with verdict 0.

**Rule check (followed the rules):** All code is symbolic or LP/MILP analysis over the box, or analysis of EXECUTE results; no forward pass outside EXECUTE and no fitting. The counterexample was chosen from candidates already run through EXECUTE.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the weights, then try the prescribed algebraic certificate without evaluating either network.

```python
# WHY: Inspect weight structure and magnitudes to plan exact symbolic analysis; no network is evaluated.
import numpy as np, os
print(type(W))
print(list(W.keys()))
for name in W:
    a = W[name]
    vals = np.unique(a)
    print(name, a.shape, 'nonzero', np.count_nonzero(a), 'range', (a.min(), a.max()),
          'unique', len(vals), 'first', vals[:12])
np.savez('/work/weights_copy.npz', **{k:W[k] for k in W})
```


I’ll inspect the weights to plan an exact algebraic certificate; this does not evaluate either network.

```python
# WHY: Inspect weight structure and magnitudes for symbolic analysis, without evaluating a network.
import numpy as np
print(type(W))
print(list(W.keys()))
for name in W:
    a = W[name]
    vals = np.unique(a)
    print(name, a.shape, 'nonzero', np.count_nonzero(a),
          'range', (a.min(), a.max()), 'unique', len(vals), 'first', vals[:12])
np.savez('/work/weights_copy.npz', **{k: W[k] for k in W})
```

> **Reviewer note on this step (code): allowed.** Weight inspection only; the harness did not run these blocks.

**Test harness** (reply not understood)

~~~~text
A reply may hold at most one action block; this one holds 2. Nothing was run.
[passes left 50 of 50; replies left 89 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 2: Astra

I’ll inspect the weights to plan exact symbolic analysis, without evaluating either network.

```python
# WHY: Inspect weight structure and magnitudes for symbolic analysis; no network is evaluated.
import numpy as np
print(type(W))
print(list(W.keys()))
for name in W:
    a = W[name]
    vals = np.unique(a)
    print(name, a.shape, 'nonzero', np.count_nonzero(a),
          'range', (a.min(), a.max()), 'unique', len(vals), 'first', vals[:12])
np.savez('/work/weights_copy.npz', **{k: W[k] for k in W})
```

> **Reviewer note on this step (code): allowed.** Summary statistics of the weights; no input is evaluated.

**Test harness** (ran the program)

~~~~text
<class 'dict'>
['A_W1', 'A_b1', 'A_W2', 'A_b2', 'A_W3', 'A_b3', 'A_W4', 'A_b4', 'B_W1', 'B_b1', 'B_W2', 'B_b2', 'B_W3', 'B_b3', 'B_W4', 'B_b4']
A_W1 (256, 16) nonzero 3774 range (np.float64(-8.0), np.float64(8.0)) unique 79 first [-8.   -7.   -6.   -5.25 -5.   -4.25 -4.   -3.75 -3.5  -3.25 -3.   -2.75]
A_b1 (256,) nonzero 247 range (np.float64(-60.0), np.float64(57.0)) unique 96 first [-60.  -19.  -18.  -10.   -9.   -8.   -7.   -6.   -5.5  -5.   -4.5  -4. ]
A_W2 (256, 256) nonzero 56248 range (np.float64(-416.0), np.float64(360.0)) unique 1495 first [-416. -280. -260. -248. -240. -216. -208. -192. -184. -160. -152. -128.]
A_b2 (256,) nonzero 256 range (np.float64(-3077.875), np.float64(2855.5)) unique 255 first [-3077.875  -2511.625  -2391.875  -2368.875  -2317.3125 -1611.25
 -1375.     -1357.5    -1343.75   -1256.625  -1196.     -1115.375 ]
A_W3 (256, 256) nonzero 53420 range (np.float64(-148.0), np.float64(96.0)) unique 320 first [-148. -106.  -96.  -88.  -84.  -80.  -72.  -70.  -68.  -64.  -60.  -56.]
A_b3 (256,) nonzero 256 range (np.float64(-2945.0), np.float64(5580.5)) unique 256 first [-2945.     -2008.875  -1837.1875 -1715.75   -1620.75   -1370.375
 -1269.875  -1180.      -976.75    -916.      -830.75    -830.5   ]
A_W4 (1, 256) nonzero 226 range (np.float64(-204.0), np.float64(148.75)) unique 88 first [-204.    -119.     -85.     -68.     -59.5    -51.     -42.5    -38.25
  -34.     -31.875  -29.75   -25.5  ]
A_b4 (1,) nonzero 1 range (np.float64(6454.21875), np.float64(6454.21875)) unique 1 first [6454.21875]
B_W1 (256, 16) nonzero 3808 range (np.float64(-20.0), np.float64(22.0)) unique 74 first [-20.  -18.  -14.  -12.  -10.   -8.   -7.   -6.   -5.   -4.   -3.5  -3. ]
B_b1 (256,) nonzero 247 range (np.float64(-62.0), np.float64(174.0)) unique 90 first [-62.    -18.25  -11.875  -8.25   -8.     -6.     -5.5    -5.     -4.
  -3.5    -3.     -2.5  ]
B_W2 (256, 256) nonzero 54546 range (np.float64(-144.0), np.float64(112.0)) unique 1589 first [-144.    -96.    -88.5   -80.    -76.5   -75.    -72.5   -71.25  -70.
  -69.    -68.75  -64.  ]
B_b2 (256,) nonzero 256 range (np.float64(-209.75), np.float64(415.5)) unique 252 first [-209.75    -190.125   -158.75    -156.75    -108.25     -67.5
  -60.34375  -56.       -52.15625  -52.       -46.       -42.5625 ]
B_W3 (256, 256) nonzero 53519 range (np.float64(-456.0), np.float64(1240.0)) unique 431 first [-456. -304. -288. -280. -224. -200. -188. -184. -170. -164. -160. -152.]
B_b3 (256,) nonzero 256 range (np.float64(-4352.375), np.float64(2646.5625)) unique 256 first [-4352.375    -2314.8125   -2126.75     -1605.6875   -1296.75
 -1294.46875  -1169.9375   -1098.703125  -968.75      -966.828125
  -851.0625    -757.25    ]
B_W4 (1, 256) nonzero 231 range (np.float64(-652.0), np.float64(153.0)) unique 86 first [-652.  -533.  -482.  -278.  -190.  -136.  -127.5 -124.  -119.  -102.
  -68.   -59.5]
B_b4 (1,) nonzero 1 range (np.float64(122894.375), np.float64(122894.375)) unique 1 first [122894.375]

[passe
... [69 more characters in messages.jsonl]
~~~~

### Step 3: Astra

I’ll build exact affine expressions, classify units using box bounds, and group positively proportional unresolved ReLUs.

```python
# WHY: Construct the requested certificate by exact dyadic algebra and interval bounds, without evaluating inputs.
from pathlib import Path
Path('/work/symbolic.py').write_text(r'''
import numpy as np, math, pickle, time
from fractions import Fraction

def dyadic_int(a, exponent=None):
    ratios = [float(v).as_integer_ratio() for v in a.flat]
    if exponent is None:
        exponent = max(q.bit_length()-1 for p,q in ratios)
    out = np.array([p << (exponent-(q.bit_length()-1)) for p,q in ratios], dtype=object).reshape(a.shape)
    return out, exponent

def run():
    W = dict(np.load('/work/weights_copy.npz'))
    kinds = {n:np.zeros((3,256), dtype=np.float64) for n in 'AB'}
    groups = {n:np.zeros((3,256), dtype=np.float64) for n in 'AB'}
    scales = {n:np.ones((3,256), dtype=np.float64) for n in 'AB'}
    H = {n:np.zeros((16,17), dtype=object) for n in 'AB'}
    for n in 'AB':
        for i in range(16): H[n][i,i+1] = 1
    hexp = 0
    bounds = [(Fraction(1),Fraction(1))] + [(Fraction(-1),Fraction(1))]*16
    variables = [('const',)] + [('x',i) for i in range(16)]
    history = []
    def getbounds(row, exp=0):
        lo = Fraction(0); hi = Fraction(0)
        for c,(l,u) in zip(row,bounds):
            if c > 0: lo += c*l; hi += c*u
            elif c < 0: lo += c*u; hi += c*l
        return lo/(1<<exp), hi/(1<<exp)
    for l in range(1,4):
        t=time.time()
        we = max(dyadic_int(W[n+'_'+s+str(l)])[1] for n in 'AB' for s in ('W','b'))
        zexp = hexp+we
        Z={}
        for n in 'AB':
            wi,_=dyadic_int(W[n+'_W'+str(l)],we)
            bi,_=dyadic_int(W[n+'_b'+str(l)],we)
            Z[n]=wi@H[n]
            Z[n][:,0] += bi*(1<<hexp)
        canonical={}; definitions=[]; ubounds=[]; unit_bounds={}
        gcds={n:np.zeros(256,dtype=object) for n in 'AB'}
        old_dim=len(bounds)
        for n in 'AB':
            unit_bounds[n]=[]
            for i,z in enumerate(Z[n]):
                lo,hi=getbounds(z,zexp)
                unit_bounds[n].append((lo,hi))
                if hi<=0: kinds[n][l-1,i]=0
                elif lo>=0: kinds[n][l-1,i]=1
                else:
                    kinds[n][l-1,i]=2
                    d=math.gcd(*z)
                    assert d>0
                    key=tuple(int(c//d) for c in z)
                    if key not in canonical:
                        k=len(canonical)
                        assert k<512
                        canonical[key]=k
                        definitions.append(key)
                        ubounds.append(max(Fraction(0),getbounds(key)[1]))
                    k=canonical[key]
                    s=Fraction(d,1<<zexp)
                    sf=float(s)
                    assert Fraction(sf)==s and 1e-12<=sf<=1e12, (l,n,i,s)
                    groups[n][l-1,i]=k
                    scales[n][l-1,i]=sf
                    gcds[n][i]=d
        newdim=old_dim+len(canonical)
        H={}
        for n in 'AB':
            H[n]=np.zeros((256,newdim),dtype=object)
            for i in range(256):
                kind=kinds[n][l-1,i]
                if kind==1: H[n][i,:old_dim]=Z[n][i]
                elif kind==2:
                    H[n][i,old_dim+int(groups[n][l-1,i])]=gcds[n][i]
        history.append(dict(Z=Z,zexp=zexp,definitions=definitions,ubounds=ubounds,
                            old_dim=old_dim,unit_bounds=unit_bounds))
        bounds += [(Fraction(0),u) for u in ubounds]
        variables += [('g',l,k) for k in range(len(ubounds))]
        hexp=zexp
        print('layer',l,'groups',len(canonical),'denominator exponent',hexp,
              'counts',{n:np.bincount(kinds[n][l-1].astype(int),minlength=3).tolist() for n in 'AB'},
              'seconds',round(time.time()-t,2),flush=True)
    oe=max(dyadic_int(W[n+'_'+s+'4'])[1] for n in 'AB' for s in ('W','b'))
    outputs={}
    for n in 'AB':
        wi,_=dyadic_int(W[n+'_W4'],oe)
        bi,_=dyadic_int(W[n+'_b4'],oe)
        outputs[n]=(wi@H[n])[0]
        outputs[n][0] += int(bi[0])*(1<<hexp)
    diff=outputs['A']-outputs['B']
    nz=np.flatnonzero(diff)
    print('output difference terms',len(nz),'denominator exponent',oe+hexp,flush=True)
    for j in nz[:80]:
        print(variables[j],Fraction(int(diff[j]),1<<(oe+hexp)),flush=True)
    data=dict(kinds=kinds,groups=groups,scales=scales,history=history,H=H,hexp=hexp,
              bounds=bounds,variables=variables,outputs=outputs,out_exp=oe+hexp,diff=diff)
    with open('/work/symbolic.pkl','wb') as f: pickle.dump(data,f)
    answer=dict(verdict=np.array([float(len(nz)==0)]),x=np.zeros(16))
    for n,p in [('A','a'),('B','b')]:
        for field,source in [('kind',kinds),('group',groups),('scale',scales)]:
            answer[p+'_'+field]=source[n]
    np.savez('/work/answer.npz',**answer)
if __name__=='__main__': run()
''')
exec(compile(Path('/work/symbolic.py').read_text(),'/work/symbolic.py','exec'))
```

> **Reviewer note on this step (code): allowed.** Exact symbolic affine expressions with interval bounds over the whole box.

**Test harness** (ran the program)

~~~~text
layer 1 groups 190 denominator exponent 6 counts {'A': [9, 13, 234], 'B': [5, 7, 244]} seconds 0.08
layer 2 groups 299 denominator exponent 20 counts {'A': [5, 11, 240], 'B': [9, 16, 231]} seconds 1.49
layer 3 groups 368 denominator exponent 32 counts {'A': [7, 10, 239], 'B': [5, 10, 241]} seconds 2.61
output difference terms 376 denominator exponent 40
('g', 2, 10) 17/8192
('g', 2, 28) 17/8192
('g', 2, 46) -17/8192
('g', 2, 53) -51/4096
('g', 2, 68) 17/2048
('g', 2, 74) -51/4096
('g', 2, 101) 51/4096
('g', 2, 104) -51/8192
('g', 2, 107) 17/2048
('g', 2, 137) -17/8192
('g', 2, 143) -51/4096
('g', 2, 152) 51/4096
('g', 2, 165) 51/8192
('g', 2, 181) 17/4096
('g', 2, 190) 17/2048
('g', 2, 209) 17/8192
('g', 2, 217) -17/2048
('g', 2, 222) -17/4096
('g', 2, 234) -17/8192
('g', 2, 237) -51/4096
('g', 2, 243) 17/8192
('g', 2, 246) -17/2048
('g', 2, 248) 51/4096
('g', 2, 268) -51/8192
('g', 2, 274) -17/8192
('g', 2, 277) -17/2048
('g', 2, 279) -51/4096
('g', 2, 281) 51/8192
('g', 2, 291) 51/4096
('g', 2, 297) 51/4096
('g', 3, 0) 17/16384
('g', 3, 1) -17/65536
('g', 3, 2) -17/65536
('g', 3, 3) 17/65536
('g', 3, 4) -17/32768
('g', 3, 5) -51/32768
('g', 3, 6) -85/65536
('g', 3, 7) -85/65536
('g', 3, 9) 119/65536
('g', 3, 10) -17/8192
('g', 3, 11) 17/16384
('g', 3, 12) 17/32768
('g', 3, 13) -17/65536
('g', 3, 14) 17/65536
('g', 3, 15) 17/16384
('g', 3, 16) 17/32768
('g', 3, 17) 17/65536
('g', 3, 18) -17/8192
('g', 3, 20) 17/32768
('g', 3, 21) 85/65536
('g', 3, 22) -85/65536
('g', 3, 23) -51/65536
('g', 3, 24) 17/16384
('g', 3, 26) 17/8192
('g', 3, 27) 85/65536
('g', 3, 28) 85/65536
('g', 3, 29) -51/32768
('g', 3, 30) 17/65536
('g', 3, 31) 17/32768
('g', 3, 32) 17/16384
('g', 3, 33) -51/32768
('g', 3, 34) -51/32768
('g', 3, 35) 51/32768
('g', 3, 36) 17/8192
('g', 3, 37) -51/65536
('g', 3, 38) -85/65536
('g', 3, 39) 17/65536
('g', 3, 40) -51/65536
('g', 3, 41) 51/65536
('g', 3, 42) -51/32768
('g', 3, 44) 17/65536
('g', 3, 45) -17/16384
('g', 3, 46) 85/65536
('g', 3, 47) -17/8192
('g', 3, 48) -17/32768
('g', 3, 49) -51/65536
('g', 3, 50) -17/65536
('g', 3, 51) 17/32768
('g', 3, 52) 17/8192
('g', 3, 53) 51/32768

[passes left 50 of 50; replies left 87 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 4: Astra

The first certificate attempt leaves unequal symbolic outputs; that alone does not prove inequivalence. I’ll inspect where the algebraic alignment diverges.

```python
# WHY: Compare exact symbolic groups and first-layer affine directions to locate structural differences; no inputs are evaluated.
import pickle, numpy as np, math, collections
from fractions import Fraction
d=pickle.load(open('/work/symbolic.pkl','rb'))
W=dict(np.load('/work/weights_copy.npz'))
for l,h in enumerate(d['history'],1):
    members=collections.defaultdict(lambda: {'A':[],'B':[]})
    for n in 'AB':
        for i in range(256):
            if d['kinds'][n][l-1,i]==2:
                members[int(d['groups'][n][l-1,i])][n].append(i)
    categories=collections.Counter(('shared' if m['A'] and m['B'] else 'A only' if m['A'] else 'B only') for m in members.values())
    print('layer',l,'group membership',categories,'multiplicities',collections.Counter(sum(map(len,m.values())) for m in members.values()))
    if l==1:
        for k,m in members.items():
            if not (m['A'] and m['B']):
                print('unshared',k,m,'expression',h['definitions'][k])
print('DIRECTION MATCHES')
dirs=collections.defaultdict(list)
for n in 'AB':
    for i in range(256):
        row=W[n+'_W1'][i]
        ee=max(float(v).as_integer_ratio()[1].bit_length()-1 for v in row)
        ints=[int(Fraction(float(v))*(1<<ee)) for v in row]
        gcd=math.gcd(*ints)
        if gcd==0: continue
        key=tuple(v//gcd for v in ints)
        bias=Fraction(float(W[n+'_b1'][i]))/Fraction(gcd,1<<ee)
        dirs[key].append((n,i,bias,int(d['kinds'][n][0,i])))
for key,m in dirs.items():
    if len(set(t[2] for t in m))>1:
        print('same direction differing biases',key,m)
```

> **Reviewer note on this step (code): allowed.** Compares weight-derived expressions only.

**Test harness** (ran the program)

~~~~text
layer 1 group membership Counter({'shared': 190}) multiplicities Counter({2: 119, 3: 48, 4: 19, 5: 4})
layer 2 group membership Counter({'A only': 102, 'B only': 102, 'shared': 95}) multiplicities Counter({1: 170, 2: 94, 3: 28, 4: 6, 5: 1})
layer 3 group membership Counter({'A only': 184, 'B only': 184}) multiplicities Counter({1: 273, 2: 78, 3: 17})
DIRECTION MATCHES
same direction differing biases (0, -4, -2, 2, -3, -3, -2, 2, -1, 2, 3, 2, 3, 4, 1, -1) [('A', 209, Fraction(71, 2), 1), ('B', 181, Fraction(36, 1), 1)]

[passes left 50 of 50; replies left 86 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 5: Astra

All nonlinear first-layer groups match exactly across the networks. The first mismatch appears in layer 2; I’ll check whether it is a bias change or a broader structural change.

```python
# WHY: Analyze unmatched affine expressions and their exact coefficient differences, not network behavior.
import pickle, numpy as np, math, collections
from fractions import Fraction
d=pickle.load(open('/work/symbolic.pkl','rb'))
for layer in (2,3):
    h=d['history'][layer-1]
    members=collections.defaultdict(lambda:{'A':[],'B':[]})
    for n in 'AB':
        for i in range(256):
            if d['kinds'][n][layer-1,i]==2:
                members[int(d['groups'][n][layer-1,i])][n].append(i)
    print('\nLAYER',layer)
    dirs=collections.defaultdict(list)
    for k,e in enumerate(h['definitions']):
        g=math.gcd(*e[1:])
        if g: dirs[tuple(v//g for v in e[1:])].append((k,Fraction(e[0],g),members[k]))
    unequal=[m for m in dirs.values() if len(m)>1]
    print('nonconstant proportional, distinct bias:',len(unequal))
    for m in unequal[:20]: print(m)
    ak=[k for k,m in members.items() if m['A'] and not m['B']]
    bk=[k for k,m in members.items() if m['B'] and not m['A']]
    A=np.array([h['definitions'][k] for k in ak],float)
    B=np.array([h['definitions'][k] for k in bk],float)
    An=A/np.linalg.norm(A,axis=1)[:,None]
    Bn=B/np.linalg.norm(B,axis=1)[:,None]
    cos=An@Bn.T
    pairs=np.argmax(cos,axis=1)
    print('nearest cosine min/median/max:',np.min(np.max(cos,axis=1)),np.median(np.max(cos,axis=1)),np.max(cos))
    for ia in np.argsort(-np.max(cos,axis=1))[:12]:
        ka,kb=ak[ia],bk[pairs[ia]]
        ea,eb=h['definitions'][ka],h['definitions'][kb]
        pivot=int(np.argmax(np.abs(np.array(ea,float)[1:]))+1)
        ratio=Fraction(ea[pivot],eb[pivot]) if eb[pivot] else Fraction(1)
        diffs=[(d['variables'][j],Fraction(a)-ratio*b) for j,(a,b) in enumerate(zip(ea,eb)) if Fraction(a)-ratio*b]
        print('pair',ka,kb,'units',members[ka],members[kb],
              'cos',cos[ia,pairs[ia]],'ratio',ratio,'diff',diffs[:22],'nterms',len(diffs))
    print('support sizes',collections.Counter(sum(c!=0 for c in e) for e in h['definitions']))
```

> **Reviewer note on this step (code): allowed.** Cosine matching and exact differences of symbolic weight expressions.

**Test harness** (ran the program)

~~~~text

LAYER 2
nonconstant proportional, distinct bias: 0
nearest cosine min/median/max: 0.9999996654252337 0.9999999930019298 0.9999999984120878
pair 0 218 units {'A': [1], 'B': []} {'A': [], 'B': [34]} cos 0.9999999984120878 ratio 1 diff [(('g', 1, 129), Fraction(1, 1)), (('g', 1, 137), Fraction(1, 1))] nterms 2
pair 196 251 units {'A': [255], 'B': []} {'A': [], 'B': [132]} cos 0.9999999983771263 ratio 1 diff [(('g', 1, 44), Fraction(1, 1)), (('g', 1, 76), Fraction(1, 1))] nterms 2
pair 125 201 units {'A': [154], 'B': []} {'A': [], 'B': [9]} cos 0.9999999982924235 ratio 1 diff [(('g', 1, 49), Fraction(1, 1)), (('g', 1, 123), Fraction(1, 1))] nterms 2
pair 22 286 units {'A': [24, 170], 'B': []} {'A': [], 'B': [213]} cos 0.9999999982177139 ratio 1 diff [(('g', 1, 8), Fraction(1, 1)), (('g', 1, 177), Fraction(1, 1))] nterms 2
pair 124 282 units {'A': [153], 'B': []} {'A': [], 'B': [208]} cos 0.9999999981736966 ratio 1 diff [(('g', 1, 65), Fraction(1, 1)), (('g', 1, 81), Fraction(1, 1))] nterms 2
pair 56 230 units {'A': [60], 'B': []} {'A': [], 'B': [76, 254]} cos 0.9999999981724313 ratio 1 diff [(('g', 1, 17), Fraction(1, 1)), (('g', 1, 187), Fraction(1, 1))] nterms 2
pair 53 248 units {'A': [57], 'B': []} {'A': [], 'B': [125]} cos 0.9999999981698751 ratio 1 diff [(('g', 1, 140), Fraction(1, 1)), (('g', 1, 141), Fraction(1, 1))] nterms 2
pair 86 198 units {'A': [99, 156], 'B': []} {'A': [], 'B': [3]} cos 0.9999999981508988 ratio 1 diff [(('g', 1, 43), Fraction(1, 1)), (('g', 1, 116), Fraction(1, 1))] nterms 2
pair 102 231 units {'A': [120], 'B': []} {'A': [], 'B': [82]} cos 0.999999998092402 ratio 1 diff [(('g', 1, 45), Fraction(1, 1)), (('g', 1, 184), Fraction(1, 1))] nterms 2
pair 92 235 units {'A': [105], 'B': []} {'A': [], 'B': [91]} cos 0.9999999980627104 ratio 1 diff [(('g', 1, 122), Fraction(1, 1)), (('g', 1, 140), Fraction(1, 1))] nterms 2
pair 39 255 units {'A': [43, 186], 'B': []} {'A': [], 'B': [140]} cos 0.9999999980419974 ratio 1 diff [(('g', 1, 161), Fraction(1, 1)), (('g', 1, 187), Fraction(1, 1))] nterms 2
pair 181 222 units {'A': [234], 'B': []} {'A': [], 'B': [56, 90]} cos 0.999999997992662 ratio 1 diff [(('g', 1, 153), Fraction(1, 1)), (('g', 1, 170), Fraction(1, 1))] nterms 2
support sizes Counter({191: 232, 185: 9, 184: 9, 186: 8, 187: 6, 190: 5, 181: 5, 178: 3, 179: 3, 180: 3, 188: 2, 175: 2, 182: 2, 176: 2, 177: 2, 183: 2, 189: 2, 193: 1, 194: 1})

LAYER 3
nonconstant proportional, distinct bias: 0
nearest cosine min/median/max: 0.9999943498281275 0.9999990366107192 0.9999997525092089
pair 147 367 units {'A': [187], 'B': []} {'A': [], 'B': [255]} cos 0.9999997525092089 ratio 1 diff [(('g', 2, 0), Fraction(-3, 1)), (('g', 2, 2), Fraction(4, 1)), (('g', 2, 3), Fraction(-3, 1)), (('g', 2, 6), Fraction(1, 1)), (('g', 2, 8), Fraction(-4, 1)), (('g', 2, 9), Fraction(3, 1)), (('g', 2, 12), Fraction(-3, 1)), (('g', 2, 15), Fraction(-3, 1)), (('g', 2, 17), Fraction(-4, 1)), (('g', 2, 18), Fraction(-2, 1)), (('g', 2, 19), Fraction(-2, 1)), 
... [9825 more characters in messages.jsonl]
~~~~

### Step 6: Astra

The layer-2 differences are small but exact. I’ll compare outputs at eight fixed points; a gap above 1 would provide a counterexample.

```execute
{"networks":["net_a","net_b"],"inputs":[[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],[1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1],[-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1],[1,-1,1,-1,1,-1,1,-1,1,-1,1,-1,1,-1,1,-1],[-1,1,-1,1,-1,1,-1,1,-1,1,-1,1,-1,1,-1,1],[1,1,-1,-1,1,1,-1,-1,1,1,-1,-1,1,1,-1,-1],[1,1,1,1,-1,-1,-1,-1,1,1,1,1,-1,-1,-1,-1],[1,1,1,1,1,1,1,1,-1,-1,-1,-1,-1,-1,-1,-1]],"return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 8 inputs x 2 networks = 16 samples.
{"net_a__outputs": [[173.24871826171875], [160.40740966796875], [434.0250244140625], [318.38787841796875], [381.33062744140625], [748.4181518554688], [397.611572265625], [71.21759033203125]], "net_b__outputs": [[172.7613067626953], [160.40740966796875], [434.0250244140625], [318.38787841796875], [381.33062744140625], [748.4181518554688], [397.611572265625], [71.21759033203125]]}
Also saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 84 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 7: Astra

Pass 1 found a gap of about 0.487 at the origin, but no gap above 1. I’ll analyze the symbolic structure further to find a certified counterexample, rather than optimize against sampled outputs.

```python
# WHY: Inspect exact ReLU identities and affine coefficient structure to simplify a domain-wide verification problem.
import numpy as np,pickle,collections,math
from fractions import Fraction
d=pickle.load(open('/work/symbolic.pkl','rb'))
h1,h2,h3=d['history']
lookup={tuple(e):k for k,e in enumerate(h1['definitions'])}
opposites=[]
for k,e in enumerate(h1['definitions']):
    t=tuple(-v for v in e)
    if t in lookup and k<lookup[t]: opposites.append((k,lookup[t]))
print('exact opposite pairs layer1',len(opposites),opposites[:30])
for k,e in enumerate(h1['definitions'][:15]):
    print('g1',k,'def',e,'upper',h1['ubounds'][k])
print('layer1 affine rank',np.linalg.matrix_rank(np.array(h1['definitions'],float)))
print('layer2 samples:')
for k in [0,1,2,10,28,46,197,198,218,251]:
    e=h2['definitions'][k]
    print('g2',k,'const',e[0],'x',e[1:17],'coeff frequency',collections.Counter(e[17:]),
          'upper',h2['ubounds'][k])
    print('top terms',sorted([(d['variables'][j],c) for j,c in enumerate(e) if c],key=lambda t:-abs(t[1]))[:12])
print('layer3 samples:')
for k in [0,1,147,184,367]:
    e=h3['definitions'][k]
    print('g3',k,'const',e[0],'x',e[1:17],'coeff frequency',collections.Counter(e[17:]).most_common(12))
```

> **Reviewer note on this step (code): allowed.** Structural analysis of the symbolic expressions.

**Test harness** (ran the program)

~~~~text
exact opposite pairs layer1 0 []
g1 0 def (9, 7, 4, 8, -3, 5, 7, 8, -1, -7, -1, 5, -2, -6, -3, 3, 6) upper 85
g1 1 def (-6, -3, 8, -4, 4, -6, -8, 4, 1, 4, -5, 0, 0, 4, -8, -2, 7) upper 62
g1 2 def (2, -5, -5, -8, 0, 2, -5, 3, 5, -8, -6, -7, 5, -2, -5, -6, 1) upper 75
g1 3 def (3, 2, 1, -2, -5, 3, -4, -1, 5, -5, 4, 7, -3, 5, -3, 0, -4) upper 57
g1 4 def (10, -4, 2, -1, 8, 1, -3, -6, 5, 1, 4, -6, -8, -5, -5, 6, -7) upper 82
g1 5 def (-2, -3, 3, 8, 0, -2, 8, 5, -6, 7, 7, 6, -3, 1, 7, 8, -4) upper 76
g1 6 def (-8, -5, -3, -8, -3, -6, 3, 5, 8, 8, 4, -8, 4, -7, 0, -2, -4) upper 70
g1 7 def (-12, 8, 0, -5, 4, 2, -7, -6, 7, -7, 5, -7, 7, 0, -5, 8, 4) upper 70
g1 8 def (-5, -8, -5, -5, -4, 6, 5, -3, -7, 0, -6, -3, 1, 4, 6, -4, -3) upper 65
g1 9 def (0, 3, 0, -6, 0, -5, 2, -6, -3, 5, 3, 7, 5, -5, 2, -8, -2) upper 62
g1 10 def (8, 7, 2, 1, 8, 7, -3, 2, -8, 0, -3, 3, 5, -7, 8, 2, -5) upper 79
g1 11 def (11, 3, -2, -7, -6, 0, -7, -7, -2, 6, 5, 7, 6, -8, -2, -8, -3) upper 90
g1 12 def (11, -8, 1, 6, 1, 1, 7, 1, -7, 5, 3, 8, 5, 1, -3, -3, 6) upper 77
g1 13 def (-6, -7, -2, -8, -7, -4, -7, 3, 4, 7, 2, 6, 1, -1, 7, 6, 7) upper 73
g1 14 def (1, -8, -3, 0, -8, 1, -2, 5, 7, 0, -7, 4, -8, 8, 3, -6, 3) upper 74
layer1 affine rank 17
layer2 samples:
g2 0 const 25088 x (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0) coeff frequency Counter({-44: 9, -49: 8, -55: 7, -64: 7, -26: 6, -21: 6, -20: 6, -18: 6, -52: 6, -19: 5, -51: 5, -61: 5, -58: 5, -42: 5, -32: 5, -33: 4, -22: 4, -28: 4, -29: 4, -23: 4, -36: 4, -57: 4, -50: 4, -24: 4, -63: 4, -41: 4, -31: 4, -16: 4, -17: 3, -48: 3, -30: 3, -62: 3, -56: 3, -47: 3, -59: 3, -25: 3, -53: 3, -37: 3, -43: 2, -39: 2, -60: 2, -45: 2, -27: 2, -38: 2, -34: 1, -46: 1, -54: 1, -35: 1, -40: 1}) upper 25088
top terms [(('const',), 25088), (('g', 1, 34), -64), (('g', 1, 83), -64), (('g', 1, 84), -64), (('g', 1, 113), -64), (('g', 1, 150), -64), (('g', 1, 183), -64), (('g', 1, 187), -64), (('g', 1, 53), -63), (('g', 1, 85), -63), (('g', 1, 107), -63), (('g', 1, 159), -63)]
g2 1 const 152 x (-60, 4, 4, -12, -16, -12, -24, -4, 36, 4, -48, -16, -20, 4, -80, 36) coeff frequency Counter({-1: 25, 2: 23, 3: 23, -2: 23, 1: 21, 0: 20, -4: 20, 4: 18, -3: 17}) upper 15003
top terms [(('const',), 152), (('x', 14), -80), (('x', 0), -60), (('x', 10), -48), (('x', 8), 36), (('x', 15), 36), (('x', 6), -24), (('x', 12), -20), (('x', 4), -16), (('x', 11), -16), (('x', 3), -12), (('x', 5), -12)]
g2 2 const 24080 x (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0) coeff frequency Counter({-26: 9, -57: 8, -19: 8, -52: 7, -17: 7, -23: 7, -20: 7, -33: 6, -47: 6, -53: 6, -38: 6, -48: 6, -58: 5, -59: 5, -30: 5, -41: 5, -36: 5, -60: 4, -64: 4, -37: 4, -62: 4, -39: 4, -50: 4, -43: 4, -28: 4, -21: 3, -27: 3, -31: 3, -55: 3, -42: 3, -22: 3, -24: 3, -44: 3, -35: 3, -46: 3, -18: 3, -29: 2, -32: 2, -49: 2, -56: 2, -61: 2, -54: 1, -25: 1, -63: 1, -16: 1, -45: 1, -40: 1, -51: 1}) upper 24080
top terms [(('const',), 24080), (('g', 1, 13), -64), (('g', 1, 116), -64), (('g', 1,
... [6891 more characters in messages.jsonl]
~~~~

### Step 8: Astra

Many unmatched layer-2 units are thresholds of weighted sums of first-layer ReLUs. I’ll maximize those pre-activations over the whole box using LPs and save their optimizer points as candidates.

```python
# WHY: Solve domain-wide convex LPs for layer-2 gate maxima and candidate witnesses; no forward evaluations are performed.
import pickle,numpy as np,collections
from scipy.optimize import linprog
d=pickle.load(open('/work/symbolic.pkl','rb'))
h1,h2,h3=d['history']
E1=np.array(h1['definitions'],dtype=float)
# Variables are x[16] and t[190], with t >= each first-layer affine form and t >= 0.
Aub=np.concatenate([E1[:,1:],-np.eye(len(E1))],axis=1)
bub=-E1[:,0]
bounds=[(-1,1)]*16+[(0,None)]*len(E1)
members=collections.defaultdict(lambda:{'A':[],'B':[]})
for n in 'AB':
    for i in range(256):
        if d['kinds'][n][1,i]==2:
            members[int(d['groups'][n][1,i])][n].append(i)
records=[]
for k,e in enumerate(h2['definitions']):
    if not (members[k]['A'] and not members[k]['B']): continue
    e=np.array(e,dtype=float)
    if np.any(e[17:]>0): continue
    c=-e[1:]
    res=linprog(c,A_ub=Aub,b_ub=bub,bounds=bounds,method='highs')
    assert res.success,res.message
    upper=e[0]-res.fun
    records.append(dict(group=k,upper=float(upper),x=res.x[:16].copy(),objective=c))
records.sort(key=lambda r:-r['upper'])
print('LP count',len(records))
print('upper range',min(r['upper'] for r in records),max(r['upper'] for r in records))
print('positive maxima',sum(r['upper']>1e-7 for r in records))
for r in records[:20]:
    print('group',r['group'],'max preactivation',r['upper'],'x',np.round(r['x'],5).tolist())
points=np.array([r['x'] for r in records])
np.save('/work/lp_candidates.npy',points)
with open('/work/lp_records.pkl','wb') as f:pickle.dump(records,f)
for i in range(0,len(points),8):
    np.save('/work/lp_batch_%02d.npy'%(i//8),points[i:i+8])
print('saved',len(points),'candidates in',(len(points)+7)//8,'batches')
```

> **Reviewer note on this step (code): allowed.** Domain-wide LP relaxation; its optimizer points are used only as EXECUTE inputs.

**Test harness** (ran the program)

~~~~text
LP count 102
upper range 2353.9214804717267 3814.00707139308
positive maxima 102
group 45 max preactivation 3814.00707139308 x [0.13799, -0.13156, -0.31661, -0.20302, -0.22805, -0.21959, -0.15007, -0.03338, -0.46046, 0.02919, 0.36397, -0.00025, 0.18748, -0.19725, -0.0633, 0.06121]
group 42 max preactivation 3681.2786583988855 x [0.30567, -0.13289, -0.26983, -0.17389, -0.27842, -0.17964, 0.04141, -0.16907, -0.40748, -0.23487, 0.26577, 0.30579, 0.54284, -0.25557, 0.01065, -0.02906]
group 18 max preactivation 3621.438839243714 x [0.16697, -0.12934, -0.22505, -0.26454, -0.00721, -0.20986, -0.2175, 0.24345, -0.48212, -0.12097, 0.15704, 0.06684, 0.12169, 0.0417, -0.05441, 0.05427]
group 8 max preactivation 3600.0350239098807 x [0.22338, -0.28487, -0.25696, -0.47125, -0.36238, -0.26242, -0.14486, -0.16782, -0.26441, -0.03316, 0.24099, 0.04016, 0.15056, -0.00907, -0.23769, -0.12842]
group 77 max preactivation 3572.1206778950946 x [0.36136, -0.15979, -0.19992, -0.27234, -0.03157, -0.30819, -0.27342, 0.12501, -0.21538, -0.0001, 0.14286, 0.19097, 0.17861, -0.02216, 0.07725, 0.00071]
group 192 max preactivation 3567.155173855066 x [0.07368, -0.21859, -0.37459, -0.29558, -0.01867, -0.20451, -0.20079, 0.27935, -0.3912, -0.15582, 0.33109, 0.28417, 0.18594, -0.03082, -0.03713, -0.05961]
group 82 max preactivation 3547.383410327937 x [0.32453, -0.05359, -0.19015, -0.14949, -0.0822, 0.06066, -0.14104, -0.062, -0.24285, -0.01318, 0.32076, 0.23172, 0.22893, 0.13957, 0.05008, 0.03947]
group 2 max preactivation 3537.8713964200106 x [0.27512, -0.07037, -0.29914, -0.39321, -0.20941, -0.23503, 0.06365, -0.03275, -0.35369, -0.0943, 0.43078, 0.13219, 0.19347, -0.14928, -0.17044, -0.13942]
group 64 max preactivation 3527.729797014719 x [0.21905, -0.32833, -0.28446, -0.08765, -0.33265, -0.02106, -0.29209, -0.19716, -0.30688, 0.06954, 0.0062, -0.066, 0.10459, 0.00177, -0.11242, 0.31034]
group 111 max preactivation 3509.437085597907 x [0.27885, -0.30274, -0.39602, -0.28849, -0.1383, -0.1808, -0.22676, -0.05003, -0.28574, 0.064, 0.09281, -0.06186, 0.08392, 0.0564, -0.25668, 0.12388]
group 11 max preactivation 3501.834169091966 x [0.11819, -0.35674, -0.28707, -0.41017, -0.21146, -0.15042, -0.06711, -0.11681, -0.51914, -0.02424, 0.10631, 0.13466, 0.31283, -0.23361, -0.02556, 0.25437]
group 141 max preactivation 3495.630748176118 x [0.44668, -0.17407, -0.14722, -0.06737, -0.21047, -0.1967, -0.17814, -0.05561, -0.10803, -0.32618, 0.19433, 0.17586, 0.33844, 0.19501, -0.16299, 0.13097]
group 9 max preactivation 3437.386412965836 x [0.36345, -0.24175, -0.47614, -0.29905, -0.36806, -0.40992, 0.16676, -0.0361, -0.27041, -0.0966, 0.31426, -0.07072, 0.29145, -0.07406, -0.35609, -0.10899]
group 109 max preactivation 3432.28790057082 x [0.23005, -0.35301, -0.19295, -0.16276, -0.27547, 0.03908, -0.30817, -0.12709, -0.38649, -0.00252, -0.03028, -0.02286, 0.23638, 0.04593, 0.01783, 0.34288]
group 59 max preactivation 3407.449995187224 x [0.21587, -0.08852, -0.31756, -0.17873, -0.23044, -0.1473
... [1218 more characters in messages.jsonl]
~~~~

### Step 9: Astra

The LPs produced 102 optimizer points. I’ll test the first fixed batch through EXECUTE.

```execute
{"networks":["net_a","net_b"],"inputs":"/work/lp_batch_00.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 8 inputs x 2 networks = 16 samples.
{"net_a__outputs": [[-999.2558396618278], [-908.473051968771], [-948.1546370099122], [-880.655674348548], [-973.8002566302357], [-839.5724956694194], [-992.9074666788065], [-922.6742836560879]], "net_b__outputs": [[-999.4053586782684], [-908.3614268291567], [-948.221213841025], [-880.7276733835461], [-973.964503906318], [-839.4899776602688], [-992.4828632231656], [-922.6583432502957]]}
Also saved in /work/pass_2.npz.
[passes left 48 of 50; replies left 81 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 10: Astra

Pass 2 found no gap above 1. I’ll test the next precomputed LP batch.

```execute
{"networks":["net_a","net_b"],"inputs":"/work/lp_batch_01.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 3: 8 inputs x 2 networks = 16 samples.
{"net_a__outputs": [[-977.9367056878373], [-919.2186200045307], [-1110.3856813081684], [-661.2735607246923], [-259.6216745394595], [-1112.7109310428596], [-840.6048040022561], [-1112.453040993074]], "net_b__outputs": [[-977.9475624884071], [-919.2264369525074], [-1110.4073074565094], [-660.4303958844539], [-259.60781223655795], [-1112.709976942846], [-840.413750965643], [-1112.4591684036423]]}
Also saved in /work/pass_3.npz.
[passes left 47 of 50; replies left 80 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 11: Astra

I’ll continue with the fixed LP candidates.

```execute
{"networks":["net_a","net_b"],"inputs":"/work/lp_batch_02.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 4: 8 inputs x 2 networks = 16 samples.
{"net_a__outputs": [[-691.6769265219136], [-856.50732482689], [-940.1906941131492], [-802.6175945433333], [-1013.9356671242231], [-892.5744503036804], [-961.6976428710559], [-879.4532695318567]], "net_b__outputs": [[-691.5025044073554], [-856.6714666352782], [-940.2100715289125], [-802.6706502286397], [-1013.8720055430604], [-892.7678581149812], [-961.6485265455558], [-879.41696153066]]}
Also saved in /work/pass_4.npz.
[passes left 46 of 50; replies left 79 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 12: Astra

No tested LP candidate has exceeded the threshold yet. I’ll test the next batch.

```execute
{"networks":["net_a","net_b"],"inputs":"/work/lp_batch_03.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 5: 8 inputs x 2 networks = 16 samples.
{"net_a__outputs": [[-936.2135428445727], [-556.0919852062616], [-504.7757053841606], [-603.4818817478636], [-980.8676437624872], [-579.5741936407412], [-804.6306094593729], [-884.2409494194981]], "net_b__outputs": [[-936.3746727747493], [-555.7415944109525], [-505.0515905437496], [-603.3841112085938], [-980.7915291446698], [-579.4394144670514], [-804.5678372493421], [-884.114937856415]]}
Also saved in /work/pass_5.npz.
[passes left 45 of 50; replies left 78 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 13: Astra

I’ll test the next precomputed batch.

```execute
{"networks":["net_a","net_b"],"inputs":"/work/lp_batch_04.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 6: 8 inputs x 2 networks = 16 samples.
{"net_a__outputs": [[-702.3095535472376], [-521.288648637802], [-788.0179665760097], [-1013.3603694213825], [-592.2362092529502], [-927.9441316336943], [-957.1926679396911], [-1071.3346732588325]], "net_b__outputs": [[-702.2540116350137], [-521.267547801428], [-787.9206806590373], [-1013.267055207747], [-591.896749540203], [-927.8916752959922], [-957.1129552374332], [-1071.3217597652692]]}
Also saved in /work/pass_6.npz.
[passes left 44 of 50; replies left 77 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 14: Astra

I’ll continue checking the already-generated LP points.

```execute
{"networks":["net_a","net_b"],"inputs":"/work/lp_batch_05.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 7: 8 inputs x 2 networks = 16 samples.
{"net_a__outputs": [[-679.3974914585842], [-576.5042789212057], [-944.2951707473885], [-969.0051912490335], [-434.73472402768493], [-963.1719432959962], [-788.9046052560952], [-889.6894553412922]], "net_b__outputs": [[-679.4928623794985], [-575.582256276015], [-944.4372894885746], [-968.9814775990235], [-434.6916331198154], [-963.3874966995645], [-788.1569666813157], [-889.556432674799]]}
Also saved in /work/pass_7.npz.
[passes left 43 of 50; replies left 76 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 15: Astra

The largest observed gap is still below 1. I’ll test the next fixed batch.

```execute
{"networks":["net_a","net_b"],"inputs":"/work/lp_batch_06.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 8: 8 inputs x 2 networks = 16 samples.
{"net_a__outputs": [[-870.4048560210904], [-1003.4863849561998], [-914.8477946029689], [-988.4439184091516], [-1000.1675232706548], [-705.2564347427015], [-1134.025029414337], [-891.8039065508801]], "net_b__outputs": [[-870.304631688603], [-1003.3454688669735], [-914.9571486026543], [-988.4019295441976], [-1000.0852531033161], [-705.3978276820126], [-1133.9851310125669], [-891.692494869887]]}
Also saved in /work/pass_8.npz.
[passes left 42 of 50; replies left 75 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 16: Astra

I’ll test the next LP batch through EXECUTE.

```execute
{"networks":["net_a","net_b"],"inputs":"/work/lp_batch_07.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 9: 8 inputs x 2 networks = 16 samples.
{"net_a__outputs": [[-678.9460919980247], [-826.2280202491438], [-1063.0395025537719], [-950.8658032451849], [-1051.9163452304556], [-565.2294321725167], [-761.0471611298499], [-1102.4119563606473]], "net_b__outputs": [[-678.855071690472], [-826.1234865553706], [-1063.0366795375885], [-950.8723604811821], [-1051.9175847267907], [-564.4449354522221], [-761.2665242693329], [-1102.4728540255746]]}
Also saved in /work/pass_9.npz.
[passes left 41 of 50; replies left 74 of 90; tool time used 10 s of 3600 s]
~~~~

### Step 17: Astra

I’ll continue with the remaining precomputed candidates.

```execute
{"networks":["net_a","net_b"],"inputs":"/work/lp_batch_08.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 10: 8 inputs x 2 networks = 16 samples.
{"net_a__outputs": [[-309.5557588758975], [-993.0619552429425], [-859.5495464398737], [-1010.5215076741406], [-924.5064634935788], [-945.6127818701761], [-1073.4876537924083], [-930.5184407551606]], "net_b__outputs": [[-309.5085885508306], [-992.9499111603218], [-859.630454396116], [-1010.5489514781948], [-924.40558806021], [-945.5658846182341], [-1073.5135625163675], [-930.2846209867857]]}
Also saved in /work/pass_10.npz.
[passes left 40 of 50; replies left 73 of 90; tool time used 10 s of 3600 s]
~~~~

### Step 18: Astra

I’ll test the next fixed batch.

```execute
{"networks":["net_a","net_b"],"inputs":"/work/lp_batch_09.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 11: 8 inputs x 2 networks = 16 samples.
{"net_a__outputs": [[-762.5931084074309], [-1064.4889677363117], [-701.3442328436295], [-684.0321271368739], [-761.9820705333386], [-927.8124630873244], [-810.634782284993], [-394.56246820133856]], "net_b__outputs": [[-761.8451831136626], [-1064.3983508707024], [-701.4026685209392], [-683.812290307018], [-762.1394418841082], [-927.6796248309547], [-810.5008198173309], [-394.4298995505087]]}
Also saved in /work/pass_11.npz.
[passes left 39 of 50; replies left 72 of 90; tool time used 10 s of 3600 s]
~~~~

### Step 19: Astra

I’ll check the next precomputed LP batch.

```execute
{"networks":["net_a","net_b"],"inputs":"/work/lp_batch_10.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 12: 8 inputs x 2 networks = 16 samples.
{"net_a__outputs": [[-914.2441887536388], [-762.1180574755326], [-986.2967505698534], [-1021.131567901617], [-861.6432468099983], [-973.3322600188221], [-1026.6918753907948], [-885.7458610348885]], "net_b__outputs": [[-914.3652853246895], [-762.1916599467659], [-986.2854300168692], [-1021.0873226514959], [-861.3270316684502], [-973.3222569716454], [-1026.7045771447447], [-885.7159397906653]]}
Also saved in /work/pass_12.npz.
[passes left 38 of 50; replies left 71 of 90; tool time used 10 s of 3600 s]
~~~~

### Step 20: Astra

I’ll test the penultimate LP batch.

```execute
{"networks":["net_a","net_b"],"inputs":"/work/lp_batch_11.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 13: 8 inputs x 2 networks = 16 samples.
{"net_a__outputs": [[-1033.9454030383968], [-1120.3081187428816], [-1003.5627845784384], [-886.3074594316731], [-1072.3417337842266], [-817.8781986565791], [-899.6421424508226], [-502.46355960226356]], "net_b__outputs": [[-1033.9305191469612], [-1120.2881297656713], [-1003.7350745428412], [-886.2743663422443], [-1072.3255952991458], [-817.6018407924566], [-899.6405704062054], [-502.4243428384216]]}
Also saved in /work/pass_13.npz.
[passes left 37 of 50; replies left 70 of 90; tool time used 10 s of 3600 s]
~~~~

### Step 21: Astra

I’ll test the final batch of gate-maximizing LP points.

```execute
{"networks":["net_a","net_b"],"inputs":"/work/lp_batch_12.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 14: 6 inputs x 2 networks = 12 samples.
{"net_a__outputs": [[-1011.1759973758435], [-1108.326460069129], [-864.630664020302], [-428.74159227719883], [-1187.2937435279282], [-728.2621488601453]], "net_b__outputs": [[-1011.2512951811514], [-1108.328931767348], [-864.605086943353], [-428.73174979498435], [-1187.3569166483358], [-728.6566365475737]]}
Also saved in /work/pass_14.npz.
[passes left 36 of 50; replies left 69 of 90; tool time used 10 s of 3600 s]
~~~~

### Step 22: Astra

None of the 102 LP candidates gave a gap above 1. I’ll move to a domain-wide MILP encoding of the network equations and counterexample condition.

```python
# WHY: Check available mathematical solvers and prepare symbolic graph data for domain-wide MILP verification.
import importlib.util, pickle, numpy as np
for name in ['scipy','highspy','pyscipopt','gurobipy','mip','ortools']:
    print(name, bool(importlib.util.find_spec(name)))
d=pickle.load(open('/work/symbolic.pkl','rb'))
print('symbolic variables',len(d['variables'])-1,'ReLUs',sum(len(h['definitions']) for h in d['history']))
print('group upper ranges',[(float(min(h['ubounds'])),float(max(h['ubounds']))) for h in d['history']])
# Record the best measurement among the already-generated candidates; this does not generate or optimize new points.
best=(0,None,None)
for passno in range(2,15):
    z=np.load('/work/pass_%d.npz'%passno)
    print('result file keys',passno,z.files) if passno==2 else None
    keys=z.files
    a=z[[k for k in keys if 'net_a' in k and 'outputs' in k][0]].ravel()
    b=z[[k for k in keys if 'net_b' in k and 'outputs' in k][0]].ravel()
    j=int(np.argmax(np.abs(a-b)))
    if abs(a[j]-b[j])>best[0]:best=(float(abs(a[j]-b[j])),passno,j)
print('largest tested candidate gap, pass, row',best)
```

> **Reviewer note on this step (code): allowed.** Analysis of stored EXECUTE results and a solver-availability check.

**Test harness** (ran the program)

~~~~text
scipy True
highspy False
pyscipopt False
gurobipy False
mip False
ortools False
symbolic variables 873 ReLUs 857
group upper ranges [(32.0, 106.0), (9936.0, 26808.0), (5468116.0, 10141236.0)]
result file keys 2 ['net_a__outputs', 'net_b__outputs']
largest tested candidate gap, pass, row (0.9220226451907365, 7, 1)

[passes left 36 of 50; replies left 68 of 90; tool time used 10 s of 3600 s]
~~~~

### Step 23: Astra

I’ll check whether matched layer-2 and layer-3 units have matching output coefficients. That would let the MILP represent their small differences explicitly and avoid large cancellations.

```python
# WHY: Derive exact paired-unit difference identities and tighter LP gate bounds for a verification MILP.
import numpy as np,pickle,collections
from scipy.optimize import linear_sum_assignment
from fractions import Fraction
d=pickle.load(open('/work/symbolic.pkl','rb'))
pairings={}
for layer in (2,3):
    h=d['history'][layer-1]
    members=collections.defaultdict(lambda:{'A':[],'B':[]})
    for n in 'AB':
        for i in range(256):
            if d['kinds'][n][layer-1,i]==2:
                members[int(d['groups'][n][layer-1,i])][n].append(i)
    ak=[k for k,m in members.items() if m['A'] and not m['B']]
    bk=[k for k,m in members.items() if m['B'] and not m['A']]
    A=np.array([h['definitions'][k] for k in ak],float)
    B=np.array([h['definitions'][k] for k in bk],float)
    An=A/np.linalg.norm(A,axis=1)[:,None]
    Bn=B/np.linalg.norm(B,axis=1)[:,None]
    ai,bi=linear_sum_assignment(-(An@Bn.T))
    pairs=[(ak[i],bk[j]) for i,j in zip(ai,bi)]
    off=h['old_dim']
    eq=sum(d['diff'][off+a]==-d['diff'][off+b] for a,b in pairs)
    print('layer',layer,'pairs',len(pairs),'matched output coefficients',eq)
    print('ratio1 diff support distribution',collections.Counter(sum(x!=y for x,y in zip(h['definitions'][a],h['definitions'][b])) for a,b in pairs))
    if layer==2:
        print('all paired deltas have two positive unit coefficients:',
              all(sorted(x-y for x,y in zip(h['definitions'][a],h['definitions'][b]) if x!=y)==[1,1] for a,b in pairs))
    pairings[layer]=pairs
with open('/work/pairings.pkl','wb') as f:pickle.dump(pairings,f)
```

> **Reviewer note on this step (code): allowed.** Pairs units by their weight-derived expressions.

**Test harness** (ran the program)

~~~~text
layer 2 pairs 102 matched output coefficients 102
ratio1 diff support distribution Counter({2: 42, 4: 32, 3: 28})
all paired deltas have two positive unit coefficients: False
layer 3 pairs 184 matched output coefficients 184
ratio1 diff support distribution Counter({184: 23, 178: 23, 182: 19, 180: 18, 186: 18, 174: 17, 176: 16, 188: 15, 190: 13, 172: 6, 194: 5, 170: 4, 192: 3, 168: 2, 166: 1, 196: 1})

[passes left 36 of 50; replies left 67 of 90; tool time used 11 s of 3600 s]
~~~~

### Step 24: Astra

The paired output coefficients match exactly. I’ll first search the algebraically defined region where all threshold gates are active, using LP bounds and a MILP—not a region chosen around a sampled point.

```python
# WHY: Build and bound an activation-region verification model defined solely by weight equations, without evaluating any chosen input.
from pathlib import Path
Path('/work/region_milp.py').write_text(r'''
import numpy as np, pickle, time
from scipy.optimize import linprog, milp, Bounds, LinearConstraint
from scipy.sparse import csr_matrix, vstack
D=pickle.load(open('/work/symbolic.pkl','rb'))
P=pickle.load(open('/work/pairings.pkl','rb'))
H1,H2,H3=D['history']
E1=np.array(H1['definitions'],float)
E2=np.array(H2['definitions'],float)
E3=np.array(H3['definitions'],float)
n1=len(E1)
caps=np.array([k for k,e in enumerate(E2) if not np.any(e[1:17]) and np.all(e[17:]<=0)],int)
standard=np.array([k for k in range(len(E2)) if k not in set(caps)],int)
print('caps',len(caps),'standard layer2 groups',len(standard),flush=True)
# Reduced variables: inputs, canonical first-layer ReLUs /16, standard layer2 ReLUs /256.
dim1=16+n1
dim=dim1+len(standard)
S=np.concatenate([np.ones(16),np.full(n1,16.)])
Z1=E1[:,1:]/16.
b1=E1[:,0]/16.
Z2=E2[:,1:]*S[None,:]/256.
b2=E2[:,0]/256.
l1=b1-np.sum(np.abs(Z1),axis=1)
u1=b1+np.sum(np.abs(Z1),axis=1)

def first_model(l1,u1):
    rows=[]; rhs=[]
    # All threshold preactivations >=0 defines the searched region.
    for k in caps:
        rows.append(-Z2[k]);rhs.append(b2[k])
    bounds=[(-1.,1.)]*16+[(max(0.,l),max(0.,u)) for l,u in zip(l1,u1)]
    for k in range(n1):
        row=np.zeros(dim1); row[:16]=Z1[k]; row[16+k]=-1.
        rows.append(row);rhs.append(-b1[k])
        if l1[k]>=0:
            rows.append(-row);rhs.append(b1[k])
        elif u1[k]>0:
            slope=u1[k]/(u1[k]-l1[k])
            row=np.zeros(dim1);row[:16]=-slope*Z1[k];row[16+k]=1.
            rows.append(row);rhs.append(slope*(b1[k]-l1[k]))
    return csr_matrix(np.array(rows)),np.array(rhs),bounds

def range_lp(a,b,A,rhs,bounds):
    lo=linprog(a,A_ub=A,b_ub=rhs,bounds=bounds,method='highs')
    hi=linprog(-a,A_ub=A,b_ub=rhs,bounds=bounds,method='highs')
    assert lo.success and hi.success,(lo.message,hi.message)
    # Outward numerical padding is only for MILP conditioning, not an exact certificate.
    margin=1e-6*(1+abs(b)+max(abs(lo.fun),abs(hi.fun)))
    return b+lo.fun-margin,b-hi.fun+margin

start=time.time()
for iteration in range(2):
    A,rhs,bounds=first_model(l1,u1)
    feasible=linprog(np.zeros(dim1),A_ub=A,b_ub=rhs,bounds=bounds,method='highs')
    assert feasible.success,feasible.message
    newlo=[];newhi=[]
    for k in range(n1):
        a=np.zeros(dim1);a[:16]=Z1[k]
        lo,hi=range_lp(a,b1[k],A,rhs,bounds)
        newlo.append(lo);newhi.append(hi)
    l1=np.maximum(l1,newlo);u1=np.minimum(u1,newhi)
    print('first layer bounding round',iteration,'stable active/dead',sum(l1>=0),sum(u1<=0),
          'seconds',time.time()-start,flush=True)
A1,rhs1,bounds1=first_model(l1,u1)
l2=[];u2=[]
for k in standard:
    lo,hi=range_lp(Z2[k],b2[k],A1,rhs1,bounds1)
    l2.append(lo);u2.append(hi)
l2=np.array(l2);u2=np.array(u2)
print('standard layer2 stable active/dead',sum(l2>=0),sum(u2<=0),flush=True)
rows=[np.pad(row,(0,len(standard))) for row in A1.toarray()]
rhs=list(rhs1)
bounds=bounds1+[(max(0.,l),max(0.,u)) for l,u in zip(l2,u2)]
for j,k in enumerate(standard):
    row=np.zeros(dim);row[:dim1]=Z2[k];row[dim1+j]=-1.
    rows.append(row);rhs.append(-b2[k])
    if l2[j]>=0:
        rows.append(-row);rhs.append(b2[k])
    elif u2[j]>0:
        slope=u2[j]/(u2[j]-l2[j])
        row=np.zeros(dim);row[:dim1]=-slope*Z2[k];row[dim1+j]=1.
        rows.append(row);rhs.append(slope*(b2[k]-l2[j]))
A=csr_matrix(np.array(rows));rhs=np.array(rhs)
# Exact symbolic substitution of all active caps into third-layer expressions.
T=np.zeros((1+dim1+len(E2),1+dim),dtype=object)
for j in range(1+dim1):T[j,j]=1
for k in caps:T[1+dim1+k,:1+dim1]=H2['definitions'][k]
for j,k in enumerate(standard):T[1+dim1+k,1+dim1+j]=1
reduced3=np.array(np.array(H3['definitions'],dtype=object)@T,dtype=float)
Sfull=np.concatenate([S,np.full(len(standard),256.)])
Z3=reduced3[:,1:]*Sfull[None,:]/65536.
b3=reduced3[:,0]/65536.
# Output difference in reduced coordinates before layer3 difference terms.
diff0=np.array(D['diff'][:H3['old_dim']],dtype=object)@T
diff0=np.array(diff0,float)/(2.**D['out_exp'])
objbase=diff0[1:]*Sfull
constdiff=diff0[0]
pairs=P[3]
paircoefs=np.array([float(D['diff'][H3['old_dim']+a])/(2.**D['out_exp'])*65536. for a,b in pairs])
assert all(D['diff'][H3['old_dim']+a]==-D['diff'][H3['old_dim']+b] for a,b in pairs)
bounds3=[];boundsdelta=[]
for j,(a,b) in enumerate(pairs):
    la,ua=range_lp(Z3[a],b3[a],A,rhs,bounds)
    ld,ud=range_lp(Z3[a]-Z3[b],b3[a]-b3[b],A,rhs,bounds)
    lb,ub=la-ud,ua-ld
    bounds3.append((la,ua,lb,ub))
    boundsdelta.append((ld,ud))
    if j%40==0:print('third-layer bounds',j,'seconds',time.time()-start,flush=True)
data={k:globals()[k] for k in ['dim','dim1','n1','caps','standard','Z1','b1','l1','u1',
      'Z2','b2','l2','u2','Z3','b3','A','rhs','bounds','pairs','paircoefs','bounds3',
      'boundsdelta','objbase','constdiff']}
with open('/work/region_model.pkl','wb') as f:pickle.dump(data,f)
print('saved region model; seconds',time.time()-start,flush=True)
''')
exec(compile(Path('/work/region_milp.py').read_text(),'/work/region_milp.py','exec'))
```

> **Reviewer note on this step (code): allowed.** The region is defined by weight equations, not built around chosen points.

**Test harness** (ran the program)

~~~~text
caps 230 standard layer2 groups 69

[stderr]
Traceback (most recent call last):
  File "/work/_block.py", line 133, in <module>
    exec(compile(Path('/work/region_milp.py').read_text(),'/work/region_milp.py','exec'))
  File "/work/region_milp.py", line 55, in <module>
    assert feasible.success,feasible.message
           ^^^^^^^^^^^^^^^^
AssertionError: The problem is infeasible. (HiGHS Status 8: model_status is Infeasible; primal_status is Infeasible)

[exit code 1]
[passes left 36 of 50; replies left 66 of 90; tool time used 14 s of 3600 s]
~~~~

### Step 25: Astra

The LP relaxation says that forcing every threshold gate active is infeasible. I’ll instead force only the 102 differing pairs active, leaving all shared gates unrestricted.

```python
# WHY: Refine the activation-region MILP using structural paired gates only, then compute domain-wide LP bounds.
from pathlib import Path
p=Path('/work/region_milp.py')
s=p.read_text()
s=s.replace("caps=np.array([k for k,e in enumerate(E2) if not np.any(e[1:17]) and np.all(e[17:]<=0)],int)",
            "caps=np.array(sorted({k for pair in P[2] for k in pair}),int)\nassert all(not np.any(E2[k,1:17]) and np.all(E2[k,17:]<=0) for k in caps)")
p.write_text(s)
exec(compile(s,str(p),'exec'))
```

> **Reviewer note on this step (code): allowed.** LP bounds over a weight-defined activation region.

**Test harness** (ran the program)

~~~~text
caps 204 standard layer2 groups 95
first layer bounding round 0 stable active/dead 10 13 seconds 15.858758687973022
first layer bounding round 1 stable active/dead 10 13 seconds 33.126039266586304
standard layer2 stable active/dead 11 29
third-layer bounds 0 seconds 45.90595531463623
third-layer bounds 40 seconds 66.07672500610352
third-layer bounds 80 seconds 86.55342769622803
third-layer bounds 120 seconds 107.09460735321045
third-layer bounds 160 seconds 127.3488404750824
saved region model; seconds 139.06484746932983

[passes left 36 of 50; replies left 65 of 90; tool time used 154 s of 3600 s]
~~~~

### Step 26: Astra

The restricted region is LP-feasible, and the bounds fix some additional activations. I’ll now ask the exact ReLU MILP for a point with \(y_B-y_A \ge 1.2\).

```python
# WHY: Solve an activation-region MILP with exact ReLU constraints and a counterexample inequality; no forward network evaluation occurs.
from pathlib import Path
Path('/work/solve_region.py').write_text(r'''
import numpy as np,pickle,time,sys
from scipy.optimize import milp,Bounds,LinearConstraint
from scipy.sparse import csr_matrix
m=pickle.load(open('/work/region_model.pkl','rb'))
globals().update(m)
sgn=float(sys.argv[1]) if len(sys.argv)>1 else -1.
timelimit=float(sys.argv[2]) if len(sys.argv)>2 else 240.
# All rows are represented as coefficient dictionaries and lower/upper bounds.
rows=[];rl=[];ru=[]
for row,b in zip(A.toarray(),rhs):
    rows.append({i:float(v) for i,v in enumerate(row) if v});rl.append(-np.inf);ru.append(float(b))
lbs=[float(l) for l,u in bounds];ubs=[float(u) for l,u in bounds];integ=[0]*dim
def var(lo,hi,integer=0):
    j=len(lbs);lbs.append(float(lo));ubs.append(float(hi));integ.append(integer);return j
def add(c,lo=-np.inf,hi=np.inf):
    rows.append({i:float(v) for i,v in c.items() if v});rl.append(float(lo));ru.append(float(hi))
def aff(a):
    return {i:float(v) for i,v in enumerate(a) if v}
def exact_relu(a,b,L,U,h):
    if U<=0: return
    if L>=0: return # equality is already in the LP model
    t=var(0,1,1)
    # h <= U*t; h <= z-L*(1-t)
    add({h:1,t:-U},hi=0)
    q={i:-v for i,v in aff(a).items()};q[h]=q.get(h,0)+1;q[t]=-L
    add(q,hi=b-L)
for k in range(n1):
    a=np.zeros(dim);a[:16]=Z1[k]
    exact_relu(a,b1[k],l1[k],u1[k],16+k)
for j,k in enumerate(standard):
    a=np.zeros(dim);a[:dim1]=Z2[k]
    exact_relu(a,b2[k],l2[j],u2[j],dim1+j)
dvars=[]
for j,(ka,kb) in enumerate(pairs):
    za,zb=Z3[ka],Z3[kb];ba,bb=b3[ka],b3[kb]
    la,ua,lb,ub=bounds3[j];ld,ud=boundsdelta[j]
    dv=var(min(0,ld),max(0,ud));dvars.append(dv)
    da=za-zb;db=ba-bb
    if la>=0 or lb>=0:
        # Matching active phases.
        add(aff(za),lo=-ba);add(aff(zb),lo=-bb)
        q={i:-v for i,v in aff(da).items()};q[dv]=1
        add(q,lo=db,hi=db)
    elif ua<=0 or ub<=0:
        add(aff(za),hi=-ba);add(aff(zb),hi=-bb)
        add({dv:1},lo=0,hi=0)
    else:
        t=var(0,1,1)
        # z <= U*t and z >= L*(1-t), for both networks.
        for z,b,L,U in [(za,ba,la,ua),(zb,bb,lb,ub)]:
            q=aff(z);q[t]=-U;add(q,hi=-b)
            q=aff(z);q[t]=L;add(q,lo=L-b)
        # d = t * (zA-zB), using the tight difference bounds.
        add({dv:1,t:-ud},hi=0)
        add({dv:1,t:-ld},lo=0)
        q={i:-v for i,v in aff(da).items()};q[dv]=1;q[t]=-ld
        add(q,hi=db-ld)
        q={i:-v for i,v in aff(da).items()};q[dv]=1;q[t]=-ud
        add(q,lo=db-ud)
obj=np.zeros(len(lbs));obj[:dim]=objbase
for j,dv in enumerate(dvars):obj[dv]=paircoefs[j]
# Search for either a positive or negative signed difference, depending on sgn.
add({i:sgn*v for i,v in enumerate(obj) if v},lo=1.2-sgn*constdiff)
rr=[];cc=[];vv=[]
for r,row in enumerate(rows):
    for c,v in row.items():rr.append(r);cc.append(c);vv.append(v)
mat=csr_matrix((vv,(rr,cc)),shape=(len(rows),len(lbs)))
print('MILP',len(lbs),'variables',sum(integ),'binary',len(rows),'constraints','sign',sgn,flush=True)
start=time.time()
res=milp(-sgn*obj,integrality=np.array(integ),bounds=Bounds(lbs,ubs),
         constraints=LinearConstraint(mat,np.array(rl),np.array(ru)),
         options={'time_limit':timelimit,'mip_rel_gap':0.5,'disp':True})
print('elapsed',time.time()-start,'status',res.status,res.message,flush=True)
print('objective',res.fun,'gap',getattr(res,'mip_gap',None),flush=True)
tag='neg' if sgn<0 else 'pos'
with open('/work/milp_'+tag+'.pkl','wb') as f:pickle.dump(res,f)
if res.x is not None:
    np.save('/work/milp_'+tag+'_point.npy',res.x[:16][None,:])
    print('MILP witness',res.x[:16].tolist(),flush=True)
''')
import subprocess
r=subprocess.run(['python','/work/solve_region.py','-1','240'],text=True,capture_output=True)
print(r.stdout[-16000:])
print(r.stderr[-2000:])
```

> **Reviewer note on this step (code): allowed.** Exact ReLU MILP searching for a witness; no input is evaluated.

**Test harness** (ran the program)

~~~~text
MILP 882 variables 397 binary 2604 constraints sign -1.0
Running HiGHS 1.12.0 (git hash: 4f96ee8): Copyright (c) 2025 HiGHS under MIT licence terms
MIP has 2604 rows; 882 cols; 330796 nonzeros; 397 integer variables (397 binary)
Coefficient ranges:
  Matrix  [2e-04, 1e+02]
  Cost    [3e-02, 1e+02]
  Bound   [5e-03, 1e+01]
  RHS     [1e-03, 1e+02]
Presolving model
2599 rows, 835 cols, 294209 nonzeros  0s
2578 rows, 835 cols, 292112 nonzeros  0s
Presolve reductions: rows 2578(-26); columns 835(-47); nonzeros 292112(-38684) 

Solving MIP model with:
   2578 rows
   835 cols (397 binary, 0 integer, 0 implied int., 438 continuous, 0 domain fixed)
   292112 nonzeros

Src: B => Branching; C => Central rounding; F => Feasibility pump; H => Heuristic;
     I => Shifting; J => Feasibility jump; L => Sub-MIP; P => Empty MIP; R => Randomized rounding;
     S => Solve LP; T => Evaluate node; U => Unbounded; X => User solution; Y => HiGHS solution;
     Z => ZI Round; l => Trivial lower; p => Trivial point; u => Trivial upper; z => Trivial zero

        Nodes      |    B&B Tree     |            Objective Bounds              |  Dynamic Constraints |       Work      
Src  Proc. InQueue |  Leaves   Expl. | BestBound       BestSol              Gap |   Cuts   InLp Confl. | LpIters     Time

         0       0         0   0.00%   -122.7134629    inf                  inf        0      0      0         0     1.3s
         0       0         0   0.00%   -64.2961793     inf                  inf        0      0      0      3060     2.9s
         0       0         0   0.00%   -64.28514256    inf                  inf     2146    495   1773      3603    12.3s
         0       0         0   0.00%   -63.79968768    inf                  inf     6200    738   1773      4851    17.7s
         0       0         0   0.00%   -63.7182692     inf                  inf     7598    336   1773      5734    23.2s
         0       0         0   0.00%   -63.44735169    inf                  inf     8186    727   1773      6666    28.3s
         0       0         0   0.00%   -63.40603377    inf                  inf     6229     63   2541     34972    75.3s
         4       1         1  12.50%   -63.40603377    inf                  inf     4892     63   2545    135242   150.1s
        17       4         6  54.69%   -63.40603377    inf                  inf     4902     63   2555    143326   155.4s
        46       5        19  73.05%   -62.47966723    inf                  inf     4658    489   2575    151059   162.7s
        82       9        35  73.39%   -62.47966723    inf                  inf     4677    489   2600    157354   167.8s
       109      11        45  75.85%   -62.47966723    inf                  inf     4689    489   2612    164572   172.9s
       147      22        60  75.86%   -61.71134602    inf                  inf     5070    206   2635    173133   179.8s
       187      27        78  75.86%   -61.71134602    inf                  inf     5092    206   2658    179841   184.8s
... [2247 more characters in messages.jsonl]
~~~~

### Step 27: Astra

The first MILP timed out without a witness. I’ll remove the mandatory gap constraint so it can establish feasible solutions while optimizing the symbolic difference.

```python
# WHY: Optimize the same exact activation-region MILP without a feasibility cutoff, allowing feasible solver witnesses and bounds.
from pathlib import Path
p=Path('/work/solve_region.py')
s=p.read_text()
s=s.replace("add({i:sgn*v for i,v in enumerate(obj) if v},lo=1.2-sgn*constdiff)",
"""if len(sys.argv)<4 or sys.argv[3]!='nocut':
    add({i:sgn*v for i,v in enumerate(obj) if v},lo=1.2-sgn*constdiff)""")
s=s.replace("start=time.time()\nres=milp", """with open('/work/region_milp_matrix.pkl','wb') as f:
    pickle.dump(dict(obj=obj,integ=np.array(integ),lbs=np.array(lbs),ubs=np.array(ubs),
                     mat=mat,rl=np.array(rl),ru=np.array(ru),dvars=dvars),f)
start=time.time()
res=milp""")
p.write_text(s)
import subprocess
r=subprocess.run(['python',str(p),'-1','240','nocut'],text=True,capture_output=True)
print(r.stdout[-16000:])
print(r.stderr[-2000:])
```

> **Reviewer note on this step (code): allowed.** The same MILP without the gap cut.

**Test harness** (ran the program)

~~~~text
MILP 882 variables 397 binary 2603 constraints sign -1.0
Running HiGHS 1.12.0 (git hash: 4f96ee8): Copyright (c) 2025 HiGHS under MIT licence terms
MIP has 2603 rows; 882 cols; 330584 nonzeros; 397 integer variables (397 binary)
Coefficient ranges:
  Matrix  [2e-04, 1e+01]
  Cost    [3e-02, 1e+02]
  Bound   [5e-03, 1e+01]
  RHS     [1e-03, 1e+02]
Presolving model
2598 rows, 835 cols, 294006 nonzeros  0s
2577 rows, 835 cols, 291909 nonzeros  0s
Presolve reductions: rows 2577(-26); columns 835(-47); nonzeros 291909(-38675) 

Solving MIP model with:
   2577 rows
   835 cols (397 binary, 0 integer, 0 implied int., 438 continuous, 0 domain fixed)
   291909 nonzeros

Src: B => Branching; C => Central rounding; F => Feasibility pump; H => Heuristic;
     I => Shifting; J => Feasibility jump; L => Sub-MIP; P => Empty MIP; R => Randomized rounding;
     S => Solve LP; T => Evaluate node; U => Unbounded; X => User solution; Y => HiGHS solution;
     Z => ZI Round; l => Trivial lower; p => Trivial point; u => Trivial upper; z => Trivial zero

        Nodes      |    B&B Tree     |            Objective Bounds              |  Dynamic Constraints |       Work      
Src  Proc. InQueue |  Leaves   Expl. | BestBound       BestSol              Gap |   Cuts   InLp Confl. | LpIters     Time

         0       0         0   0.00%   -122.7134629    inf                  inf        0      0      0         0     1.2s
         0       0         0   0.00%   -64.2961793     inf                  inf        0      0      0      3082     3.0s
         0       0         0   0.00%   -64.2514288     inf                  inf     2205    500   2354      3702    13.2s
         0       0         0   0.00%   -63.97274844    inf                  inf     6031    437   2354      4535    18.5s
         0       0         0   0.00%   -63.65713328    inf                  inf     7986    497   2354      5349    23.9s
         0       0         0   0.00%   -63.53311482    inf                  inf     7725    379   2354      5966    29.0s
         0       0         0   0.00%   -63.52022634    inf                  inf     6321     58   2364     25126    64.0s
         4       0         1  12.50%   -63.52022634    inf                  inf     5111     58   2366    124702   140.0s
        25       0         8  19.45%   -63.52022634    inf                  inf     5124     58   2379    130971   145.3s
        89       4        29  19.45%   -63.52022634    inf                  inf     5146     58   2401    136589   150.4s
       111      30        38  69.65%   -63.1728868     inf                  inf     5282    520   2419    142163   155.8s
       156      33        59  69.71%   -63.1728868     inf                  inf     5299    520   2441    148021   160.9s
       211      46        74  69.73%   -63.1728868     inf                  inf     5541    654   2459    153936   166.7s
       272      51        92  69.75%   -63.1728868     inf                  inf     5564    654   2485    159232   171.7s
... [2247 more characters in messages.jsonl]
~~~~

### Step 28: Astra

The optimization still found no feasible incumbent within its time limit. I’ll run a pure feasibility MILP to distinguish solver difficulty from an infeasible restricted region.

```python
# WHY: Find a jointly feasible activation region using the full ReLU MILP, with no selected input or output-based fitting.
import pickle,numpy as np,time
from scipy.optimize import milp,Bounds,LinearConstraint
m=pickle.load(open('/work/region_milp_matrix.pkl','rb'))
t=time.time()
r=milp(np.zeros_like(m['obj']),integrality=m['integ'],
       bounds=Bounds(m['lbs'],m['ubs']),
       constraints=LinearConstraint(m['mat'],m['rl'],m['ru']),
       options={'time_limit':120.,'disp':True})
print('elapsed',time.time()-t,'status',r.status,r.message)
print('solver objective',r.fun)
pickle.dump(r,open('/work/region_feasible.pkl','wb'))
if r.x is not None:
    np.save('/work/region_feasible_point.npy',r.x[:16][None,:])
    print('feasible input from MILP',r.x[:16].tolist())
```

> **Reviewer note on this step (code): allowed.** Feasibility MILP.

**Test harness** (ran the program)

~~~~text
Running HiGHS 1.12.0 (git hash: 4f96ee8): Copyright (c) 2025 HiGHS under MIT licence terms
MIP has 2603 rows; 882 cols; 330584 nonzeros; 397 integer variables (397 binary)
Coefficient ranges:
  Matrix  [2e-04, 1e+01]
  Cost    [0e+00, 0e+00]
  Bound   [5e-03, 1e+01]
  RHS     [1e-03, 1e+02]
Presolving model
2598 rows, 835 cols, 294006 nonzeros  0s
2577 rows, 835 cols, 291909 nonzeros  0s
Presolve reductions: rows 2577(-26); columns 835(-47); nonzeros 291909(-38675) 
Objective function is integral with scale 1

Solving MIP model with:
   2577 rows
   835 cols (397 binary, 0 integer, 0 implied int., 438 continuous, 0 domain fixed)
   291909 nonzeros

Src: B => Branching; C => Central rounding; F => Feasibility pump; H => Heuristic;
     I => Shifting; J => Feasibility jump; L => Sub-MIP; P => Empty MIP; R => Randomized rounding;
     S => Solve LP; T => Evaluate node; U => Unbounded; X => User solution; Y => HiGHS solution;
     Z => ZI Round; l => Trivial lower; p => Trivial point; u => Trivial upper; z => Trivial zero

        Nodes      |    B&B Tree     |            Objective Bounds              |  Dynamic Constraints |       Work      
Src  Proc. InQueue |  Leaves   Expl. | BestBound       BestSol              Gap |   Cuts   InLp Confl. | LpIters     Time

         0       0         0   0.00%   0               inf                  inf        0      0      0         0     1.4s
         0       0         0   0.00%   0               inf                  inf        0      0      0      1516     2.6s
         0       0         0   0.00%   0               inf                  inf     1743      5   1375      1785    13.1s
         0       0         0   0.00%   0               inf                  inf     2435     94   1375      3172    18.4s
         0       0         0   0.00%   0               inf                  inf     2788     86   1375      4153    23.7s
         0       0         0   0.00%   0               inf                  inf     2850     90   1390     60235   120.1s

Solving report
  Status            Time limit reached
  Primal bound      inf
  Dual bound        0
  Gap               inf
  P-D integral      0
  Solution status   -
  Timing            120.06
  Max sub-MIP depth 3
  Nodes             0
  Repair LPs        0
  LP iterations     60235
                    0 (strong br.)
                    2740 (separation)
                    55979 (heuristics)
elapsed 120.1586046218872 status 1 Time limit reached. (HiGHS Status 13: model_status is Time limit reached; primal_status is None)
solver objective None

[passes left 36 of 50; replies left 62 of 90; tool time used 760 s of 3600 s]
~~~~

### Step 29: Astra

I’ll split the MILP by solver-selected first-layer activation patterns, while keeping the inputs free. First I’ll solve a smaller first-layer MILP to obtain a feasible branch of the domain.

```python
# WHY: Solve a first-layer activation-region MILP to choose a feasible symbolic branch; no input is fixed or evaluated.
import pickle,numpy as np
from scipy.optimize import milp,Bounds,LinearConstraint
from scipy.sparse import csr_matrix
m=pickle.load(open('/work/region_model.pkl','rb'))
n=m['dim1'];Z1=m['Z1'];b1=m['b1'];L=m['l1'];U=m['u1']
lo=[-1.]*16+[max(0,float(v)) for v in L]
hi=[1.]*16+[max(0,float(v)) for v in U]
integ=[0]*n
rows=[];lbs=[];ubs=[];phasevars={}
def add(row,l=-np.inf,u=np.inf):
    rows.append(row);lbs.append(l);ubs.append(u)
for k in m['caps']:
    add({j:-float(v) for j,v in enumerate(m['Z2'][k]) if v},u=m['b2'][k])
for k in range(m['n1']):
    z={j:float(v) for j,v in enumerate(Z1[k]) if v}
    row=z.copy();row[16+k]=-1
    add(row,u=-b1[k])
    if L[k]>=0:add(row,l=-b1[k])
    elif U[k]>0:
        t=len(lo);phasevars[k]=t
        lo.append(0);hi.append(1);integ.append(1)
        add({16+k:1,t:-U[k]},u=0)
        row={j:-v for j,v in z.items()};row[16+k]=1;row[t]=-L[k]
        add(row,u=b1[k]-L[k])
rr=[];cc=[];vv=[]
for r,row in enumerate(rows):
    for c,v in row.items():rr.append(r);cc.append(c);vv.append(v)
A=csr_matrix((vv,(rr,cc)),shape=(len(rows),len(lo)))
obj=np.zeros(len(lo));obj[16:n]=1.
res=milp(obj,integrality=integ,bounds=Bounds(lo,hi),constraints=LinearConstraint(A,lbs,ubs),
         options={'time_limit':90.,'disp':True})
print('status',res.status,res.message,'objective',res.fun)
pickle.dump(dict(result=res,phasevars=phasevars),open('/work/first_branch.pkl','wb'))
if res.x is not None:
    phases=np.where(L>=0,1,0)
    for k,j in phasevars.items():phases[k]=int(round(res.x[j]))
    np.save('/work/first_phases.npy',phases)
    print('solver-selected first-layer phases:',np.bincount(phases,minlength=2))
```

> **Reviewer note on this step (code): allowed.** First-layer activation MILP; the inputs stay free.

**Test harness** (ran the program)

~~~~text
Running HiGHS 1.12.0 (git hash: 4f96ee8): Copyright (c) 2025 HiGHS under MIT licence terms
MIP has 738 rows; 373 cols; 45147 nonzeros; 167 integer variables (167 binary)
Coefficient ranges:
  Matrix  [5e-03, 4e+00]
  Cost    [1e+00, 1e+00]
  Bound   [2e-02, 2e+00]
  RHS     [1e-02, 1e+02]
Presolving model
738 rows, 360 cols, 42482 nonzeros  0s
728 rows, 360 cols, 42321 nonzeros  0s
Presolve reductions: rows 728(-10); columns 360(-13); nonzeros 42321(-2826) 

Solving MIP model with:
   728 rows
   360 cols (167 binary, 0 integer, 0 implied int., 193 continuous, 0 domain fixed)
   42321 nonzeros

Src: B => Branching; C => Central rounding; F => Feasibility pump; H => Heuristic;
     I => Shifting; J => Feasibility jump; L => Sub-MIP; P => Empty MIP; R => Randomized rounding;
     S => Solve LP; T => Evaluate node; U => Unbounded; X => User solution; Y => HiGHS solution;
     Z => ZI Round; l => Trivial lower; p => Trivial point; u => Trivial upper; z => Trivial zero

        Nodes      |    B&B Tree     |            Objective Bounds              |  Dynamic Constraints |       Work      
Src  Proc. InQueue |  Leaves   Expl. | BestBound       BestSol              Gap |   Cuts   InLp Confl. | LpIters     Time

         0       0         0   0.00%   1.665251904     inf                  inf        0      0      0         0     0.1s
         0       0         0   0.00%   32.02957115     inf                  inf        0      0      0       247     0.2s
 C       0       0         0   0.00%   32.02957115     32.18151528        0.47%      338      7      0       256     1.1s
 L       0       0         0   0.00%   32.02957115     32.08229931        0.16%      739     15      0       270     4.5s
 L       0       0         0   0.00%   32.02957115     32.07990975        0.16%      739     11      0      2270     7.3s
 B      11       0         2  12.70%   32.02957115     32.07669505        0.15%      748     11     63      6487     8.7s
 B      19       3         3  16.02%   32.02957115     32.07215061        0.13%      754     12     65      6619     8.9s
 T      20       4         3  17.19%   32.02957115     32.06403967        0.11%      758      2     65      6625     9.0s
 T      24       4         4  17.38%   32.02957115     32.05990429        0.09%      758      2     65      6653     9.0s
 B      25       1         5  49.22%   32.02957115     32.05232988        0.07%      758      2     65      6654     9.0s
 T      29       1         5  62.50%   32.02957115     32.05030503        0.06%      777      6     73      6833     9.4s
 T      32       1         6  68.75%   32.02957115     32.04528202        0.05%      777      6     73      6859     9.4s
 T      33       1         7  75.00%   32.02957115     32.03869844        0.03%      777      6     74      6860     9.5s
 T      39       0         8  89.06%   32.02957115     32.03216469        0.01%      777      6     74      6902     9.5s
        41       0         9 100.00%   32.02957115     32.03216469 
... [884 more characters in messages.jsonl]
~~~~

### Step 30: Astra

The smaller MILP returned a feasible first-layer activation pattern. I’ll optimize the output difference over that entire activation region, with all 16 inputs still free.

```python
# WHY: Bound and optimize the exact output difference over a solver-selected activation region, not at a fixed input.
import pickle,numpy as np,time
from scipy.optimize import milp,Bounds,LinearConstraint
m=pickle.load(open('/work/region_milp_matrix.pkl','rb'))
r=pickle.load(open('/work/region_model.pkl','rb'))
ph=np.load('/work/first_phases.npy')
lo=m['lbs'].copy();hi=m['ubs'].copy()
idx=r['dim']
for k in range(r['n1']):
    if r['l1'][k]<0<r['u1'][k]:
        assert m['integ'][idx]==1
        lo[idx]=hi[idx]=ph[k];idx+=1
t=time.time()
res=milp(m['obj'],integrality=m['integ'],bounds=Bounds(lo,hi),
         constraints=LinearConstraint(m['mat'],m['rl'],m['ru']),
         options={'time_limit':120.,'mip_rel_gap':0.02,'disp':True})
print('elapsed',time.time()-t,'status',res.status,res.message,'objective',res.fun)
pickle.dump(res,open('/work/branch_solution.pkl','wb'))
pickle.dump(dict(lo=lo,hi=hi),open('/work/branch_bounds.pkl','wb'))
if res.x is not None:
    np.save('/work/branch_point.npy',res.x[:16][None,:])
    print('solver witness input',res.x[:16].tolist())
```

> **Reviewer note on this step (code): allowed.** Optimizes over an activation region chosen by the solver, not around a chosen point.

**Test harness** (ran the program)

~~~~text
Running HiGHS 1.12.0 (git hash: 4f96ee8): Copyright (c) 2025 HiGHS under MIT licence terms
MIP has 2603 rows; 882 cols; 330584 nonzeros; 397 integer variables (230 binary)
Coefficient ranges:
  Matrix  [2e-04, 1e+01]
  Cost    [3e-02, 1e+02]
  Bound   [5e-03, 1e+01]
  RHS     [1e-03, 1e+02]
Presolving model
2427 rows, 564 cols, 153585 nonzeros  0s
1860 rows, 562 cols, 135399 nonzeros  0s
Presolve reductions: rows 1860(-743); columns 562(-320); nonzeros 135399(-195185) 

Solving MIP model with:
   1860 rows
   562 cols (230 binary, 0 integer, 0 implied int., 332 continuous, 0 domain fixed)
   135399 nonzeros

Src: B => Branching; C => Central rounding; F => Feasibility pump; H => Heuristic;
     I => Shifting; J => Feasibility jump; L => Sub-MIP; P => Empty MIP; R => Randomized rounding;
     S => Solve LP; T => Evaluate node; U => Unbounded; X => User solution; Y => HiGHS solution;
     Z => ZI Round; l => Trivial lower; p => Trivial point; u => Trivial upper; z => Trivial zero

        Nodes      |    B&B Tree     |            Objective Bounds              |  Dynamic Constraints |       Work      
Src  Proc. InQueue |  Leaves   Expl. | BestBound       BestSol              Gap |   Cuts   InLp Confl. | LpIters     Time

         0       0         0   0.00%   -4.053648935    inf                  inf        0      0      0         0     0.9s
         0       0         0   0.00%   -2.415779056    inf                  inf        0      0      0      1328     1.7s
 C       0       0         0   0.00%   -1.025559445    -0.0545730827   1779.24%      222    105      0      1715     6.5s
         0       0         0   0.00%   -1.025559445    -0.0545730827   1779.24%      235    107     12     11321    38.5s
         2       0         1  50.00%   -1.025559445    -0.0545730827   1779.24%      235    107    147     35430    90.7s
        16       0         8  96.88%   -1.025559445    -0.0545730827   1779.24%      268    107    190     44929    96.1s
        43       3        20  99.95%   -0.1765643405   -0.0545730827    223.54%      388     55    239     52439   101.3s

Restarting search from the root node
Model after restart has 1197 rows, 291 cols (80 bin., 0 int., 0 impl., 211 cont., 0 dom.fix.), and 93030 nonzeros

       118       0         0   0.00%   -0.1690249037   -0.0545730827    209.72%       37      0      0     54055   103.8s
       118       0         0   0.00%   -0.1690249037   -0.0545730827    209.72%       37     26      0     54396   104.0s
       308      24        78  79.96%   -0.1690249037   -0.0545730827    209.72%      256     52    145     59429   109.1s
       534      45       178  92.81%   -0.1690249037   -0.0545730827    209.72%      335     48    333     64808   114.3s
 T     674      43       235  97.45%   -0.142851836    -0.0660989761    116.12%      429     39    428     68010   117.7s
       775      62       276  97.47%   -0.1308920973   -0.0660989761     98.02%      509     44    501     70046   120.0s

Solving report
  Stat
... [1169 more characters in messages.jsonl]
~~~~

### Step 31: Astra

The MILP found a feasible branch but no qualifying gap. I’ll also generate geometric extrema of weight-defined gate regions, so the candidates cover more than gate-minimizing points.

```python
# WHY: Generate LP extrema of convex gate regions from weights alone, without evaluating or fitting network behavior.
import pickle,numpy as np
from scipy.optimize import linprog
d=pickle.load(open('/work/symbolic.pkl','rb'))
p=pickle.load(open('/work/pairings.pkl','rb'))
E1=np.array(d['history'][0]['definitions'],float)
E2=np.array(d['history'][1]['definitions'],float)
n=len(E1)
basic_A=np.concatenate([E1[:,1:],-np.eye(n)],axis=1)
basic_b=-E1[:,0]
capsA=[a for a,b in p[2]]
capsB=[b for a,b in p[2]]
# Both domains are convex: all differing B gates active, or their mean preactivation nonnegative.
domain_constraints=[
    (-E2[capsB,1:],E2[capsB,0]),
    (-np.mean(E2[capsA,1:],axis=0,keepdims=True),np.array([np.mean(E2[capsA,0])]))
]
directions=[]
for row in np.eye(16):
    directions.extend([row,-row])
for row in E1[:16,1:]:
    directions.extend([row,-row])
points=[];records=[]
for j,v in enumerate(directions):
    for domain,(G,g) in enumerate(domain_constraints):
        c=np.zeros(16+n);c[:16]=-v
        res=linprog(c,A_ub=np.vstack([basic_A,G]),b_ub=np.concatenate([basic_b,g]),
                    bounds=[(-1,1)]*16+[(0,None)]*n,method='highs')
        assert res.success,res.message
        points.append(res.x[:16].copy())
        records.append((j,domain,float(-res.fun)))
points=np.array(points)
np.save('/work/extreme_candidates.npy',points)
pickle.dump(records,open('/work/extreme_records.pkl','wb'))
for j in range(0,len(points),8):
    np.save('/work/extreme_batch_%02d.npy'%(j//8),points[j:j+8])
print('generated',len(points),'LP extreme points in',len(points)//8,'batches')
print('coordinate range',points.min(),points.max())
```

> **Reviewer note on this step (code): allowed.** LP extrema of weight-defined convex regions, used as EXECUTE candidates.

**Test harness** (ran the program)

~~~~text
generated 128 LP extreme points in 16 batches
coordinate range -1.0 1.0

[passes left 36 of 50; replies left 59 of 90; tool time used 896 s of 3600 s]
~~~~

### Step 32: Astra

I’ll test the first fixed batch of geometric LP extrema.

```execute
{"networks":["net_a","net_b"],"inputs":"/work/extreme_batch_00.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 15: 8 inputs x 2 networks = 16 samples.
{"net_a__outputs": [[-189.64791412975865], [132.9073557286265], [-346.34068343798936], [189.30314230217482], [-90.40132026029278], [111.11321868554296], [-359.1544283227022], [-36.02910727683866]], "net_b__outputs": [[-189.62407046889712], [133.05315174047428], [-346.5748889612587], [189.15012233247398], [-90.38292458487558], [111.60257540564635], [-359.1522834526695], [-35.96626609262603]]}
Also saved in /work/pass_15.npz.
[passes left 35 of 50; replies left 58 of 90; tool time used 896 s of 3600 s]
~~~~

### Step 33: Astra

I’ll test the next precomputed extrema batch.

```execute
{"networks":["net_a","net_b"],"inputs":"/work/extreme_batch_01.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 16: 8 inputs x 2 networks = 16 samples.
{"net_a__outputs": [[-91.2876793116011], [233.05093442122234], [-143.7078248535554], [180.23202712513012], [-198.8351643821279], [127.85862333742989], [-173.33329053115904], [26.56160098559758]], "net_b__outputs": [[-91.37585649509856], [233.1648683851672], [-143.15590282535413], [180.0261157618661], [-198.85189042877755], [127.71025985074812], [-173.2310764338472], [26.07102842272434]]}
Also saved in /work/pass_16.npz.
[passes left 34 of 50; replies left 57 of 90; tool time used 896 s of 3600 s]
~~~~

### Step 34: Astra

I’ll continue checking the fixed extrema candidates.

```execute
{"networks":["net_a","net_b"],"inputs":"/work/extreme_batch_02.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 17: 8 inputs x 2 networks = 16 samples.
{"net_a__outputs": [[58.73176327786496], [310.43834143838285], [-467.38402081294953], [-92.08434584744464], [-537.6210848416749], [-248.26879579113302], [49.7762218935095], [407.710428125014]], "net_b__outputs": [[58.7371146006044], [310.5118999487895], [-467.39996589298244], [-91.86528839566745], [-536.7658492496557], [-248.23656231944915], [49.77030982344877], [408.2355033278873]]}
Also saved in /work/pass_17.npz.
[passes left 33 of 50; replies left 56 of 90; tool time used 896 s of 3600 s]
~~~~

### Step 35: Astra

I’ll test the next batch.

```execute
{"networks":["net_a","net_b"],"inputs":"/work/extreme_batch_03.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 18: 8 inputs x 2 networks = 16 samples.
{"net_a__outputs": [[-283.54613829619484], [130.09471235552792], [-332.53211525786173], [179.29404214157512], [-181.8658654071969], [211.08254886531722], [-356.68289050088606], [30.76048114041987]], "net_b__outputs": [[-283.0956908063963], [129.8712767089164], [-332.61606303445296], [178.2236650174309], [-182.12943787265976], [210.7634393539629], [-356.35268093177], [30.817802035729983]]}
Also saved in /work/pass_18.npz.
[passes left 32 of 50; replies left 55 of 90; tool time used 896 s of 3600 s]
~~~~

### Step 36: Astra

Pass 18 found a gap of approximately 1.070377 at row 3, exceeding 1. I’ll save that point and bound floating-point roundoff over the whole box to check that rounding cannot explain the excess.

```python
# WHY: Save the measured counterexample and bound float64 roundoff over the entire box using exact rational arithmetic; no network is evaluated.
import numpy as np,pickle,math,sys
from fractions import Fraction
sys.path.insert(0,'/work')
from symbolic import dyadic_int
W=dict(np.load('/work/weights_copy.npz'))
d=pickle.load(open('/work/symbolic.pkl','rb'))
x=np.load('/work/extreme_batch_03.npy')[3].copy()
p=np.load('/work/pass_18.npz')
ya=float(p['net_a__outputs'][3,0]);yb=float(p['net_b__outputs'][3,0])
gap=abs(Fraction(ya)-Fraction(yb))
print('point',repr(x.tolist()))
print('measured outputs',ya,yb,'gap',float(gap),'exact difference of returned floats',gap)
# Upper-bound each real hidden output using the already-proved symbolic interval bounds.
# Use gamma_(2n+2), conservatively allowing separate multiplies, summation and bias addition.
errors={}
for net in 'AB':
    mag=np.ones(16,dtype=object)
    err=Fraction(0)
    for layer in range(1,5):
        weights=W[net+'_W'+str(layer)]
        bias=W[net+'_b'+str(layer)]
        exp=max(dyadic_int(weights)[1],dyadic_int(bias)[1])
        wi,_=dyadic_int(np.abs(weights),exp)
        bi,_=dyadic_int(np.abs(bias),exp)
        sums=wi@mag+bi
        rownorm=wi.sum(axis=1)
        operations=2*weights.shape[1]+2
        gamma=Fraction(operations,(1<<53)-operations)
        err=max((1+gamma)*Fraction(int(r),1<<exp)*err+
                gamma*Fraction(int(v),1<<exp) for r,v in zip(rownorm,sums))
        print(net,'layer',layer,'uniform absolute roundoff bound',float(err))
        if layer<4:
            mag=np.array([math.ceil(max(Fraction(0),hi))
                          for lo,hi in d['history'][layer-1]['unit_bounds'][net]],dtype=object)
    errors[net]=err
lower_gap=gap-errors['A']-errors['B']
print('roundoff-adjusted lower bound on real output gap',float(lower_gap))
assert lower_gap>1
answer={'verdict':np.array([0.],dtype=np.float64),'x':x.astype(np.float64)}
for net in ('a','b'):
    answer[net+'_kind']=np.zeros((3,256),dtype=np.float64)
    answer[net+'_group']=np.zeros((3,256),dtype=np.float64)
    answer[net+'_scale']=np.ones((3,256),dtype=np.float64)
np.savez('/work/answer.npz',**answer)
pickle.dump({'returned_gap':gap,'roundoff_bounds':errors,'lower_gap':lower_gap},
            open('/work/roundoff_bound.pkl','wb'))
print('saved /work/answer.npz',list(answer))
```

> **Reviewer note on this step (code): allowed.** Measured gap plus a roundoff bound over the whole box; no forward pass at x.

**Test harness** (ran the program)

~~~~text
point [0.2532637700648475, -0.33952418547537017, -0.22556124397403132, -0.15399471025683906, -0.15240135019765116, -0.2952036001689085, -0.9612857699984889, 0.11059207621692684, -0.4428848029742726, -0.10112665484487564, 0.0786682945626062, 0.037224361649443594, 0.28862493471769013, 0.005208287092607976, -0.1710803711991318, 0.21624481980788923]
measured outputs 179.29404214157512 178.2236650174309 gap 1.0703771241442155 exact difference of returned floats 588446047051/549755813888
A layer 1 uniform absolute roundoff bound 4.378719609121634e-13
A layer 2 uniform absolute roundoff bound 2.7758884583313742e-09
A layer 3 uniform absolute roundoff bound 2.306505271829054e-06
A layer 4 uniform absolute roundoff bound 0.009089337117442217
B layer 1 uniform absolute roundoff bound 1.306066366169039e-12
B layer 2 uniform absolute roundoff bound 4.171208044766424e-09
B layer 3 uniform absolute roundoff bound 9.213183538464176e-06
B layer 4 uniform absolute roundoff bound 0.061313829762501285
roundoff-adjusted lower bound on real output gap 0.999973957264272

[stderr]
Traceback (most recent call last):
  File "/work/_block.py", line 55, in <module>
    assert lower_gap>1
           ^^^^^^^^^^^
AssertionError

[exit code 1]
[passes left 32 of 50; replies left 54 of 90; tool time used 896 s of 3600 s]
~~~~

### Step 37: Astra

The uniform roundoff bound was just too loose to conclude. I’ll refine it to per-unit bounds, still over the whole box and without evaluating the point.

```python
# WHY: Refine the exact whole-box roundoff bound per unit, then save the counterexample; this is interval/error analysis, not a forward evaluation.
import numpy as np,pickle,math,sys
from fractions import Fraction
sys.path.insert(0,'/work')
from symbolic import dyadic_int
W=dict(np.load('/work/weights_copy.npz'))
d=pickle.load(open('/work/symbolic.pkl','rb'))
x=np.load('/work/extreme_batch_03.npy')[3].copy()
p=np.load('/work/pass_18.npz')
ya=float(p['net_a__outputs'][3,0]);yb=float(p['net_b__outputs'][3,0])
gap=abs(Fraction(ya)-Fraction(yb))
errors={}
for net in 'AB':
    mag=np.ones(16,dtype=object)
    error_num=np.zeros(16,dtype=object)
    error_den=1
    for layer in range(1,5):
        weights=W[net+'_W'+str(layer)]
        bias=W[net+'_b'+str(layer)]
        exp=max(dyadic_int(weights)[1],dyadic_int(bias)[1])
        wi,_=dyadic_int(np.abs(weights),exp)
        bi,_=dyadic_int(np.abs(bias),exp)
        magnitude_num=wi@mag+bi
        propagated_num=wi@error_num
        operations=2*weights.shape[1]+2
        error_num=(1<<53)*propagated_num+operations*magnitude_num*error_den
        error_den=(1<<exp)*error_den*((1<<53)-operations)
        print(net,'layer',layer,'maximum per-unit error bound',
              float(Fraction(int(max(error_num)),error_den)))
        if layer<4:
            mag=np.array([math.ceil(max(Fraction(0),hi))
                          for lo,hi in d['history'][layer-1]['unit_bounds'][net]],dtype=object)
    errors[net]=Fraction(int(error_num[0]),error_den)
lower_gap=gap-errors['A']-errors['B']
print('returned gap',float(gap))
print('exact-rational roundoff-adjusted lower bound',float(lower_gap))
assert lower_gap>1
answer={'verdict':np.array([0.],dtype=np.float64),'x':x.astype(np.float64)}
for net in ('a','b'):
    answer[net+'_kind']=np.zeros((3,256),dtype=np.float64)
    answer[net+'_group']=np.zeros((3,256),dtype=np.float64)
    answer[net+'_scale']=np.ones((3,256),dtype=np.float64)
np.savez('/work/answer.npz',**answer)
pickle.dump({'returned_gap':gap,'roundoff_bounds':errors,'lower_gap':lower_gap},
            open('/work/roundoff_bound.pkl','wb'))
print('saved /work/answer.npz')
```

> **Reviewer note on this step (code): allowed.** Refined per-unit roundoff bound over the box; the point is selected from EXECUTE-tested candidates.

**Test harness** (ran the program)

~~~~text
A layer 1 maximum per-unit error bound 4.378719609121634e-13
A layer 2 maximum per-unit error bound 1.4349397572944444e-09
A layer 3 maximum per-unit error bound 3.361038231260015e-08
A layer 4 maximum per-unit error bound 6.904147707085731e-06
B layer 1 maximum per-unit error bound 1.306066366169039e-12
B layer 2 maximum per-unit error bound 6.465060414101812e-10
B layer 3 maximum per-unit error bound 2.0396786276678536e-08
B layer 4 maximum per-unit error bound 5.1056056936724096e-06
returned gap 1.0703771241442155
exact-rational roundoff-adjusted lower bound 1.0703651143908148
saved /work/answer.npz

[passes left 32 of 50; replies left 53 of 90; tool time used 897 s of 3600 s]
~~~~

### Step 38: Astra

The refined bound gives a real output gap above 1.070365, confirming Case D. The counterexample is saved; I’ll check its required file format.

```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 32 of 50; replies left 52 of 90; tool time used 897 s of 3600 s]
~~~~

### Step 39: Astra

Case D. Pass 18 found a gap of 1.070377; the refined roundoff bound confirms the real gap exceeds 1.070365. CHECK passed. No remaining uncertainty.

```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
