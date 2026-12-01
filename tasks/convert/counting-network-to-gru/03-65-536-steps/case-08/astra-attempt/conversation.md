# Conversation: Rewrite a hand-built sequence network as a GRU (65,536 steps), case 08

| | |
|---|---|
| Task | [Rewrite a hand-built sequence network as a GRU](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 14 |
| Test runs used | 2 of 50 |
| Thinking time | 13 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver read the sparse source equations, undid the power-of-two unit scaling, and identified the automaton, a mod-24 counter, a mod-250 counter with terminal and carry predicates, the 4-tap analogue delay, the gated read-out and three sample-and-hold registers. It wrote the GRU by code: saturated Boolean candidate units for the automaton, and binary-bit counters whose update gates flip on ticks. The analogue paths are signed small-amplitude (2^-18) delays, and the hold registers load on pulse/carry24/carry250 through update gates with logit margin 40; V and c are mapped analytically.

**Rule check (followed the rules):** The GRU was written analytically from a weight-derived design, checked with a global MILP certificate, and tested only through EXECUTE. The submitted weights were never changed after the passes, so no fitting or outside execution occurred.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the weights to recover the hand-built components, then construct the GRU analytically.

```python
# WHY: Inspect supplied weight arrays and sparsity; this does not execute a network.
import numpy as np
print(type(W))
if hasattr(W, "keys"):
    print(list(W.keys()))
    for k in W:
        a = W[k]
        print(k, a.shape, a.dtype)
else:
    print(W)
```


```python
# WHY: Inspect supplied weight arrays and sparsity without executing a network.
import numpy as np
print(type(W))
if hasattr(W, "keys"):
    print(list(W.keys()))
    for k in W:
        a = W[k]
        print(k, a.shape, a.dtype)
else:
    print(W)
```

> **Reviewer note on this step (code): allowed.** Two duplicate blocks that only inspect array types and shapes; neither was run, and neither executes a network.

**Test harness** (reply not understood)

~~~~text
A reply may hold at most one action block; this one holds 2. Nothing was run.
[passes left 50 of 50; replies left 89 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 2: Astra

I’ll inspect the weights to recover the hand-built components before designing the GRU.

```python
# WHY: Inspect supplied weight arrays without executing a network.
import numpy as np
print(type(W))
if hasattr(W, "keys"):
    print(list(W.keys()))
    for k in W:
        a = W[k]
        print(k, a.shape, a.dtype)
else:
    print(W)
```

> **Reviewer note on this step (code): allowed.** Inspects the shapes of the supplied weights only.

**Test harness** (ran the program)

~~~~text
<class 'dict'>
['W', 'U', 'b', 'V', 'c']
W (40, 40) float64
U (40, 3) float64
b (40,) float64
V (4, 40) float64
c (4,) float64

[passes left 50 of 50; replies left 88 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 3: Astra

```python
# WHY: Read the sparse equations and output map directly from the source weights.
import numpy as np
np.set_printoptions(precision=12, suppress=True, linewidth=180)
for i in range(40):
    nz = np.flatnonzero(W['W'][i])
    print(f"{i:2}: b={W['b'][i]:g}, U={W['U'][i].tolist()}, recurrent={[(int(j),float(W['W'][i,j])) for j in nz]}")
print("V:\n", W['V'])
print("c:", W['c'])
np.savez('/work/source_weights.npz', **W)
```

> **Reviewer note on this step (code): allowed.** Prints the sparse weight structure; no input is involved.

**Test harness** (ran the program)

~~~~text
 0: b=0, U=[0.0, 0.0, 0.0], recurrent=[(35, 0.0625)]
 1: b=0, U=[0.0, 0.0, 0.0], recurrent=[(1, 1.0), (2, 32.0), (28, -0.5)]
 2: b=-0.125, U=[0.0, 0.0, 0.0], recurrent=[(4, 0.015625), (28, 0.015625)]
 3: b=0, U=[0.0, 0.0, 0.0], recurrent=[(4, 1.0)]
 4: b=0, U=[0.0, 0.0, 0.0], recurrent=[(0, 128.0)]
 5: b=-2, U=[-1.0, 1.0, 0.0], recurrent=[(8, 2.0), (14, 32.0), (30, 16.0), (31, 16.0)]
 6: b=0, U=[0.0, 0.0, 0.0], recurrent=[(6, 1.0), (8, 0.25), (14, 4.0), (28, -0.75), (30, 2.0), (31, 2.0)]
 7: b=0, U=[-0.0625, 0.0625, 0.0], recurrent=[(5, 0.0625), (9, 1.0), (18, -0.015625), (21, 0.03125), (25, 0.0078125), (29, 1.0), (37, 0.0625)]
 8: b=0, U=[-0.5, -0.5, 0.0], recurrent=[(5, 0.5), (9, 8.0), (18, -0.125), (21, 0.25), (25, 0.0625), (29, 8.0), (37, 0.5)]
 9: b=-0.125, U=[0.0625, -0.0625, 0.0], recurrent=[(7, 1.0), (32, 0.03125)]
10: b=0, U=[0.0, 0.0, 0.0], recurrent=[(10, 1.0), (36, 16.0), (39, -16.0)]
11: b=-0.25, U=[0.0, 0.0, 0.0], recurrent=[(3, 0.03125), (27, 2.0)]
12: b=0, U=[0.0, 0.0, 0.0], recurrent=[(16, 2.0)]
13: b=0, U=[0.0, 0.0, 0.0], recurrent=[(20, 0.5)]
14: b=-0.0625, U=[-0.03125, 0.03125, 0.0], recurrent=[(7, 0.5), (32, 0.015625)]
15: b=-2, U=[0.0, 0.0, 0.0], recurrent=[(5, 1.0), (7, 16.0), (9, 16.0), (13, 0.25), (21, 0.5), (25, 0.125), (29, 16.0), (32, 0.5), (37, 1.0)]
16: b=0, U=[0.0, 0.0, -1.0], recurrent=[]
17: b=0, U=[0.0, 0.0, 0.0], recurrent=[(17, 1.0), (27, -250.0), (28, 0.015625)]
18: b=8, U=[0.0, 0.0, 0.0], recurrent=[]
19: b=-1, U=[0.0, 0.0, 0.0], recurrent=[(16, 1.0), (39, 16.0)]
20: b=0, U=[0.0, 0.0, 0.0], recurrent=[(12, 8.0)]
21: b=-4, U=[-2.0, -2.0, 0.0], recurrent=[(7, 32.0), (32, 1.0)]
22: b=0, U=[0.0, 0.0, 0.0], recurrent=[(22, 1.0), (26, 0.25), (28, -0.0625)]
23: b=0, U=[0.0, 0.0, 0.0], recurrent=[(23, 1.0), (24, 2.0), (27, -2.0)]
24: b=-0.125, U=[0.0, 0.0, 0.0], recurrent=[(13, 0.015625), (27, 1.0)]
25: b=-16, U=[-8.0, -8.0, 0.0], recurrent=[(8, 16.0), (14, 256.0), (30, 128.0), (31, 128.0)]
26: b=-2, U=[0.0, 0.0, 0.0], recurrent=[(20, 0.125), (28, 0.25)]
27: b=-31.125, U=[0.0, 0.0, 0.0], recurrent=[(17, 1.0), (27, -250.0), (28, 0.015625)]
28: b=-184, U=[0.0, 0.0, 0.0], recurrent=[(6, 32.0), (8, 8.0), (14, 128.0), (28, -24.0), (30, 64.0), (31, 64.0)]
29: b=0, U=[0.0625, -0.0625, 0.0], recurrent=[(5, 0.0625), (9, 1.0), (18, -0.015625), (21, 0.03125), (25, 0.0078125), (29, 1.0), (37, 0.0625)]
30: b=-0.125, U=[0.0625, 0.0625, 0.0], recurrent=[(7, 1.0), (32, 0.03125)]
31: b=-0.125, U=[0.0625, 0.0625, 0.0], recurrent=[(8, 0.125), (14, 2.0), (30, 1.0), (31, 1.0)]
32: b=-4, U=[2.0, -2.0, 0.0], recurrent=[(8, 4.0), (14, 64.0), (30, 32.0), (31, 32.0)]
33: b=0, U=[0.0, 0.0, 0.0], recurrent=[(11, 1.0), (27, -2.0), (33, 1.0)]
34: b=0, U=[0.0, 0.0, 0.0], recurrent=[(19, 16.0), (34, 1.0), (39, -256.0)]
35: b=0, U=[0.0, 0.0, 1.0], recurrent=[]
36: b=-0.0625, U=[0.0, 0.0, 0.0], recurrent=[(35, 0.0625), (39, 1.0)]
37: b=0, U=[1.0, 1.0, 0.0], recurrent=[(5, 1.0), (9, 16.0), (18, -0.25), (21, 0.5), (25, 0.125), (29, 16.0), (37, 1.0)]
38
... [1740 more characters in messages.jsonl]
~~~~

### Step 4: Astra

The weights separate into discrete-state logic, two counters, analogue delays, and sample-and-hold paths. I’ll undo the power-of-two scaling to make their equations explicit.

```python
# WHY: Normalize units by inferred power-of-two scales, an exact weight transformation.
import numpy as np
s=np.array([1/16,4,1/8,8,8,2,1/4,1/8,1,1/8,1,1/4,2,8,1/16,2,1,1/8,8,1,16,4,1/2,1/4,1/8,16,2,1/8,8,1/8,1/8,1/8,4,1/4,16,1,1/16,2,8,1/16])
A=W['W']*s[None,:]/s[:,None]
B=W['U']/s[:,None]
d=W['b']/s
C=W['V']*s[None,:]
for i in range(40):
    print(f"{i:2}: b={d[i]:g}, U={B[i].tolist()}, recurrent={[(int(j),float(A[i,j])) for j in np.flatnonzero(A[i])]}")
print("Normalized V:")
for j in range(4):
    print(j,[(int(i),float(C[j,i])) for i in np.flatnonzero(C[j])])
np.savez('/work/canonical.npz', W=A,U=B,b=d,V=C,c=W['c'],s=s)
```

> **Reviewer note on this step (code): allowed.** Rescales units by powers of two, an exact transformation of the weights alone.

**Test harness** (ran the program)

~~~~text
 0: b=0, U=[0.0, 0.0, 0.0], recurrent=[(35, 1.0)]
 1: b=0, U=[0.0, 0.0, 0.0], recurrent=[(1, 1.0), (2, 1.0), (28, -1.0)]
 2: b=-1, U=[0.0, 0.0, 0.0], recurrent=[(4, 1.0), (28, 1.0)]
 3: b=0, U=[0.0, 0.0, 0.0], recurrent=[(4, 1.0)]
 4: b=0, U=[0.0, 0.0, 0.0], recurrent=[(0, 1.0)]
 5: b=-1, U=[-0.5, 0.5, 0.0], recurrent=[(8, 1.0), (14, 1.0), (30, 1.0), (31, 1.0)]
 6: b=0, U=[0.0, 0.0, 0.0], recurrent=[(6, 1.0), (8, 1.0), (14, 1.0), (28, -24.0), (30, 1.0), (31, 1.0)]
 7: b=0, U=[-0.5, 0.5, 0.0], recurrent=[(5, 1.0), (9, 1.0), (18, -1.0), (21, 1.0), (25, 1.0), (29, 1.0), (37, 1.0)]
 8: b=0, U=[-0.5, -0.5, 0.0], recurrent=[(5, 1.0), (9, 1.0), (18, -1.0), (21, 1.0), (25, 1.0), (29, 1.0), (37, 1.0)]
 9: b=-1, U=[0.5, -0.5, 0.0], recurrent=[(7, 1.0), (32, 1.0)]
10: b=0, U=[0.0, 0.0, 0.0], recurrent=[(10, 1.0), (36, 1.0), (39, -1.0)]
11: b=-1, U=[0.0, 0.0, 0.0], recurrent=[(3, 1.0), (27, 1.0)]
12: b=0, U=[0.0, 0.0, 0.0], recurrent=[(16, 1.0)]
13: b=0, U=[0.0, 0.0, 0.0], recurrent=[(20, 1.0)]
14: b=-1, U=[-0.5, 0.5, 0.0], recurrent=[(7, 1.0), (32, 1.0)]
15: b=-1, U=[0.0, 0.0, 0.0], recurrent=[(5, 1.0), (7, 1.0), (9, 1.0), (13, 1.0), (21, 1.0), (25, 1.0), (29, 1.0), (32, 1.0), (37, 1.0)]
16: b=0, U=[0.0, 0.0, -1.0], recurrent=[]
17: b=0, U=[0.0, 0.0, 0.0], recurrent=[(17, 1.0), (27, -250.0), (28, 1.0)]
18: b=1, U=[0.0, 0.0, 0.0], recurrent=[]
19: b=-1, U=[0.0, 0.0, 0.0], recurrent=[(16, 1.0), (39, 1.0)]
20: b=0, U=[0.0, 0.0, 0.0], recurrent=[(12, 1.0)]
21: b=-1, U=[-0.5, -0.5, 0.0], recurrent=[(7, 1.0), (32, 1.0)]
22: b=0, U=[0.0, 0.0, 0.0], recurrent=[(22, 1.0), (26, 1.0), (28, -1.0)]
23: b=0, U=[0.0, 0.0, 0.0], recurrent=[(23, 1.0), (24, 1.0), (27, -1.0)]
24: b=-1, U=[0.0, 0.0, 0.0], recurrent=[(13, 1.0), (27, 1.0)]
25: b=-1, U=[-0.5, -0.5, 0.0], recurrent=[(8, 1.0), (14, 1.0), (30, 1.0), (31, 1.0)]
26: b=-1, U=[0.0, 0.0, 0.0], recurrent=[(20, 1.0), (28, 1.0)]
27: b=-249, U=[0.0, 0.0, 0.0], recurrent=[(17, 1.0), (27, -250.0), (28, 1.0)]
28: b=-23, U=[0.0, 0.0, 0.0], recurrent=[(6, 1.0), (8, 1.0), (14, 1.0), (28, -24.0), (30, 1.0), (31, 1.0)]
29: b=0, U=[0.5, -0.5, 0.0], recurrent=[(5, 1.0), (9, 1.0), (18, -1.0), (21, 1.0), (25, 1.0), (29, 1.0), (37, 1.0)]
30: b=-1, U=[0.5, 0.5, 0.0], recurrent=[(7, 1.0), (32, 1.0)]
31: b=-1, U=[0.5, 0.5, 0.0], recurrent=[(8, 1.0), (14, 1.0), (30, 1.0), (31, 1.0)]
32: b=-1, U=[0.5, -0.5, 0.0], recurrent=[(8, 1.0), (14, 1.0), (30, 1.0), (31, 1.0)]
33: b=0, U=[0.0, 0.0, 0.0], recurrent=[(11, 1.0), (27, -1.0), (33, 1.0)]
34: b=0, U=[0.0, 0.0, 0.0], recurrent=[(19, 1.0), (34, 1.0), (39, -1.0)]
35: b=0, U=[0.0, 0.0, 1.0], recurrent=[]
36: b=-1, U=[0.0, 0.0, 0.0], recurrent=[(35, 1.0), (39, 1.0)]
37: b=0, U=[0.5, 0.5, 0.0], recurrent=[(5, 1.0), (9, 1.0), (18, -1.0), (21, 1.0), (25, 1.0), (29, 1.0), (37, 1.0)]
38: b=-1, U=[0.0, 0.0, 0.0], recurrent=[(3, 1.0), (5, 1.0), (7, 1.0), (9, 1.0), (21, 1.0), (25, 1.0), (29, 1.0), (32, 1.0), (37, 1.0)]
39: b=1, U=[0.0, 0.0, 0.0], recurrent=[(18, -1.0)]
Normalized V:
0 [(1, 2.0), (2, 2.0), 
... [596 more characters in messages.jsonl]
~~~~

### Step 5: Astra

I’ll use saturated Boolean gates for the automaton and binary modulo-24/modulo-250 counters. Signed, small-amplitude delay states replace the paired ReLU paths; exact update-gate holds prevent long-horizon drift.

```python
# WHY: Construct GRU weights analytically from the recovered mechanism, without behavior fitting.
import numpy as np
src=np.load('/work/canonical.npz')
H=41
G=80.0
a=2.0**-18
Wi=np.zeros((3*H,3),dtype=np.float64)
Wh=np.zeros((3*H,H),dtype=np.float64)
bi=np.zeros(3*H,dtype=np.float64)
bh=np.zeros(3*H,dtype=np.float64)
V=np.zeros((4,H),dtype=np.float64)
c=src['c'].copy()

# Default: reset=1, update=0, candidate=0.
bi[:H]=40.0
bi[H:2*H]=-40.0

auto=[5,7,8,9,14,21,25,29,30,31,32,37]
idx={s:i for i,s in enumerate(auto)}
clock=12
pulse=13
bits24=list(range(14,19))
carry24=19
bits250=list(range(20,28))
terminal249=28
carry250=29
delay=list(range(30,34))
read=34
hold0,hold1,hold2=35,36,37
mapping=dict(idx)
mapping[18]=clock

def boolean_candidate(i, coef, bias, inp=None):
    # r is a Boolean predicate; tanh(20*r) is its 0/1 value in float64.
    bi[i]=G*bias
    Wh[i,:]=0.0
    for j,v in coef.items():
        Wh[i,j]=G*v
    if inp is not None:
        Wi[i,:]=G*np.asarray(inp)
    bh[2*H+i]=20.0

def update_predicate(i, coef, bias):
    # z=sig(G*(bias + sum(coef*h_prev))).
    bi[H+i]=G*bias
    Wh[H+i,:]=0.0
    for j,v in coef.items():
        Wh[H+i,j]=G*v

# Exact one-hot transition indicators from the canonical source equations.
for s,i in idx.items():
    coeff={mapping[j]:float(src['W'][s,j]) for j in np.flatnonzero(src['W'][s])}
    boolean_candidate(i,coeff,float(src['b'][s])-.5,src['U'][s])
bi[2*H+clock]=20.0
boolean_candidate(pulse,{clock:-1.0},.5)

B=[idx[j] for j in [8,14,30,31]]
C=[idx[j] for j in [7,32]]
S=[idx[j] for j in [5,7,9,21,25,29,32,37]]

# Bit candidates complement their previous Boolean value.
for i in bits24+bits250:
    boolean_candidate(i,{i:-1.0},.5)

# Modulo 24: low 3 bits cycle modulo 8; upper bits encode 0,1,2.
for k,i in enumerate(bits24):
    coef={j:-1.0 for j in B}
    for j in bits24[:min(k,3)]:
        coef[j]=-1.0
    if k<3:
        bias=k+.5
    elif k==3:
        bias=3.5
        coef[bits24[4]]=1.0
    else:
        bias=4.5
        coef[bits24[3]]=-1.0
        coef[bits24[4]]=-1.0
    update_predicate(i,coef,bias)
coef={j:1.0 for j in B+bits24[:3]+[bits24[4]]}
boolean_candidate(carry24,coef,-4.5)

# Modulo 250, with a held predicate identifying the terminal value 249.
for k,i in enumerate(bits250):
    coef={j:-1.0 for j in bits250[:k]}
    if k==0:
        coef[carry24]=-1.0
        bias=.5
    elif k in (1,2):
        coef[carry24]=-1.0
        coef[terminal249]=1.0
        bias=k+.5
    else:
        coef[carry24]=-(k+1.0)
        coef[terminal249]=-float(k)
        bias=2*k+.5
    update_predicate(i,coef,bias)

# On a tick, new count is 249 exactly when the old count was 248.
coef={j:(1.0 if k>=3 else -1.0) for k,j in enumerate(bits250)}
boolean_candidate(terminal249,coef,-4.5)
update_predicate(terminal249,{carry24:-1.0},.5)
boolean_candidate(carry250,{carry24:1.0,terminal249:1.0},-1.5)

# Signed analogue delay, gated readout, and three exact-hold registers.
Wi[2*H+delay[0],2]=a
for prev,cur in zip(delay[:-1],delay[1:]):
    Wh[2*H+cur,prev]=1.0
bi[read]=-G*.5
for j in S:
    Wh[read,j]=G
Wh[2*H+read,delay[3]]=1.0

for dest,origin,event in [
    (hold0,delay[0],pulse),
    (hold1,delay[2],carry24),
    (hold2,delay[3],carry250),
]:
    Wh[2*H+dest,origin]=1.0
    update_predicate(dest,{event:-1.0},.5)

# Canonical output map after combining positive/negative analogue pairs.
V[0,hold1]=2/a
V[0,hold2]=1/a
V[0,read]=.5/a
V[1,hold1]=-2/a
V[1,delay[3]]=1/a
V[1,read]=1/a
V[1,carry24]=-2
V[2,delay[3]]=-1/a
V[2,S]=2
V[2,B]=1
V[2,carry250]=1
V[3,C+B]=1
V[3,hold0]=-1/a
V[3,hold2]=-2/a

answer=dict(W_ih=Wi,W_hh=Wh,b_ih=bi,b_hh=bh,V=V,c=c)
np.savez('/work/answer.npz',**answer)
np.savez('/work/design_indices.npz',auto=np.array(auto),bits24=bits24,bits250=bits250,
         B=B,C=C,S=S,delay=delay,scale=np.array(a))
print("Active units: 38; padded units: 3")
print("Maximum absolute weight:",max(np.max(np.abs(v)) for v in answer.values()))
print("Analytic tanh-only output error bounds:",
      a*a*np.array([15.5,17,4,12])/3)
print("Shapes:",{k:v.shape for k,v in answer.items()})
```

> **Reviewer note on this step (code): allowed.** Builds GRU weights analytically from the recovered mechanism; the error bound is analytic and runs no network.

**Test harness** (ran the program)

~~~~text
Active units: 38; padded units: 3
Maximum absolute weight: 524288.0
Analytic tanh-only output error bounds: [7.51848953e-11 8.24608530e-11 1.94025536e-11 5.82076609e-11]
Shapes: {'W_ih': (123, 3), 'W_hh': (123, 41), 'b_ih': (123,), 'b_hh': (123,), 'V': (4, 41), 'c': (4,)}

[passes left 50 of 50; replies left 85 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 6: Astra

The constructed weights are within the magnitude limit. I’ll compare the fixed design against the source on eight 4,096-step sequences drawn from the stated input law.

```python
# WHY: Generate legal diagnostic inputs only; no network is evaluated here.
import numpy as np
rng=np.random.default_rng(710204)
x=np.empty((8,4096,3),dtype=np.float64)
x[:,:,:2]=2*rng.integers(0,2,size=(8,4096,2))-1
x[:,:,2]=(2*rng.integers(0,128,size=(8,4096))-127)/128
np.save('/work/random_inputs.npy',x)
print(x.shape)
```

> **Reviewer note on this step (code): allowed.** Only generates inputs for EXECUTE.

**Test harness** (ran the program)

~~~~text
(8, 4096, 3)

[passes left 50 of 50; replies left 84 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 7: Astra

```execute
{"networks":["source","/work/answer.npz"],"inputs":"/work/random_inputs.npy","return":["outputs","state"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 4096, 4]", "source__state": "array of shape [8, 4096, 40]", "answer__outputs": "array of shape [8, 4096, 4]", "answer__state": "array of shape [8, 4096, 41]"}
The values are too long to print; they are saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 83 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 8: Astra

```python
# WHY: Compare outputs and corresponding recorded states from EXECUTE pass 1; no fitting.
import numpy as np
p=np.load('/work/pass_1.npz')
print("Saved arrays:",p.files)
err=p['answer__outputs']-p['source__outputs']
print("Max error per output:",np.max(np.abs(err),axis=(0,1)))
print("Max error per sequence:",np.max(np.abs(err),axis=(1,2)))
print("RMS:",np.sqrt(np.mean(err**2)))
s=np.load('/work/canonical.npz')['s']
q=p['source__state']/s
h=p['answer__state']
d=np.load('/work/design_indices.npz')
print("Automaton state error:",np.max(np.abs(h[:,:,:12]-q[:,:,d['auto']])))
for name, bits, counter, carry, modulus, outcarry in [
    ('counter24',d['bits24'],6,28,24,19),
    ('counter250',d['bits250'],17,27,250,29),
]:
    got=h[:,:,bits] @ (2.0**np.arange(len(bits)))
    expected=q[:,:,counter]-modulus*q[:,:,carry]
    print(name,"count error",np.max(np.abs(got-expected)),
          "carry error",np.max(np.abs(h[:,:,outcarry]-q[:,:,carry])),
          "source carries",np.sum(q[:,:,carry]),
          "max raw count",np.max(q[:,:,counter]))
a=float(d['scale'])
source_parts=np.stack([
    q[:,:,35]-q[:,:,16], q[:,:,0]-q[:,:,12],
    q[:,:,4]-q[:,:,20], q[:,:,3]-q[:,:,13],
    q[:,:,38]-q[:,:,15],
    q[:,:,10]+q[:,:,36]-q[:,:,34]-q[:,:,19],
    q[:,:,1]+q[:,:,2]-q[:,:,22]-q[:,:,26],
    q[:,:,33]+q[:,:,11]-q[:,:,23]-q[:,:,24],
],axis=-1)
print("Delay/read/hold errors:",np.max(np.abs(h[:,:,30:38]/a-source_parts),axis=(0,1)))
```

> **Reviewer note on this step (code): allowed.** Analyzes EXECUTE results; the weights are not changed afterwards.

**Test harness** (ran the program)

~~~~text
Saved arrays: ['source__outputs', 'source__state', 'answer__outputs', 'answer__state']
Max error per output: [4.97477615e-11 7.18110016e-11 1.89515070e-11 8.60822524e-12]
Max error per sequence: [6.72875089e-11 7.18110016e-11 7.00914882e-11 7.03703762e-11
 6.65094646e-11 6.43618492e-11 6.76809719e-11 6.54960530e-11]
RMS: 1.2416516415846155e-11
Automaton state error: 0.0
counter24 count error 0.0 carry error 0.0 source carries 402.0 max raw count 24.0
counter250 count error 0.0 carry error 0.0 source carries 0.0 max raw count 54.0
Delay/read/hold errors: [4.73787676e-12 9.47575352e-12 1.42136303e-11 1.89515070e-11
 2.36893838e-11 8.60822524e-12 1.89515070e-11 0.00000000e+00]

[passes left 49 of 50; replies left 82 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 9: Astra

Pass 1’s maximum output error was \(7.19\times10^{-11}\), with exact agreement on automaton states and counter values. The second counter did not wrap in these short runs; I’ll certify its gate inequalities over its entire state domain.

```python
# WHY: MILP bounds certify counter gates over all valid discrete states and ticks.
# This is global activation-region analysis, not sequence execution or fitting.
import numpy as np
from scipy.optimize import milp, Bounds, LinearConstraint

p=np.load('/work/answer.npz')
d=np.load('/work/design_indices.npz')
H=41
reports=[]

def certify(modulus,bits,tick_units,carry,term=None):
    bits=list(map(int,bits))
    k=len(bits)
    # Variables: old bits, tick, new bits, overflow, optional old-terminal predicate.
    tick=k
    new0=k+1
    overflow=2*k+1
    terminal=2*k+2 if term is not None else None
    n=2*k+2+(term is not None)
    rows=[]; lows=[]; highs=[]
    def add(v,lo,hi):
        rows.append(np.asarray(v,float)); lows.append(lo); highs.append(hi)
    oldnum=np.zeros(n); oldnum[:k]=2.0**np.arange(k)
    newnum=np.zeros(n); newnum[new0:new0+k]=2.0**np.arange(k)
    add(oldnum,0,modulus-1)
    add(newnum,0,modulus-1)
    relation=newnum-oldnum
    relation[tick]=-1
    relation[overflow]=modulus
    add(relation,0,0)
    if terminal is not None:
        v=oldnum.copy(); v[terminal]=-(modulus-1)
        add(v,0,np.inf)
        v=oldnum.copy(); v[terminal]=-1
        add(v,-np.inf,modulus-2)

    def affine(row):
        f=np.zeros(n)
        f[:k]=p['W_hh'][row,bits]
        tw=p['W_hh'][row,list(tick_units)]
        assert np.all(tw==tw[0])
        f[tick]=tw[0]
        if terminal is not None:
            f[terminal]=p['W_hh'][row,term]
        used=bits+list(tick_units)+([] if term is None else [term])
        other=p['W_hh'][row].copy(); other[used]=0
        assert not np.any(other)
        assert not np.any(p['W_ih'][row])
        return f,float(p['b_ih'][row]+p['b_hh'][row])

    def optimize(f,extra,maximize=False):
        rr=list(rows); ll=list(lows); uu=list(highs)
        for v,lo,hi in extra:
            rr.append(v); ll.append(lo); uu.append(hi)
        result=milp((-f if maximize else f),integrality=np.ones(n),
                    bounds=Bounds(np.zeros(n),np.ones(n)),
                    constraints=LinearConstraint(np.array(rr),ll,uu),
                    options={"mip_rel_gap":0.0})
        assert result.success, result.message
        return float(f@result.x)

    for j,u in enumerate(bits):
        f,b=affine(H+u)
        same=np.zeros(n); same[j]=-1; same[new0+j]=1
        flip=np.zeros(n); flip[j]=1; flip[new0+j]=1
        hold_min=optimize(f,[(same,0,0)])+b
        flip_max=optimize(f,[(flip,1,1)],True)+b
        reports.append((modulus,f'bit{j}',hold_min,-flip_max))
        assert hold_min>=39.999 and flip_max<=-39.999

    f,b=affine(carry)
    v=np.zeros(n); v[overflow]=1
    on_min=optimize(f,[(v,1,1)])+b
    off_max=optimize(f,[(v,0,0)],True)+b
    reports.append((modulus,'carry',on_min,-off_max))
    assert on_min>=39.999 and off_max<=-39.999

    if terminal is not None:
        f,b=affine(term)
        v=np.zeros(n); v[tick]=1
        on_min=optimize(f,[(v,1,1),(newnum,modulus-1,modulus-1)])+b
        off_max=optimize(f,[(v,1,1),(newnum,0,modulus-2)],True)+b
        reports.append((modulus,'terminal candidate',on_min,-off_max))
        assert on_min>=39.999 and off_max<=-39.999
        f,b=affine(H+term)
        hold_min=optimize(f,[(v,0,0)])+b
        load_max=optimize(f,[(v,1,1)],True)+b
        reports.append((modulus,'terminal update',hold_min,-load_max))
        assert hold_min>=39.999 and load_max<=-39.999

certify(24,d['bits24'],d['B'],19)
certify(250,d['bits250'],[19],29,28)
for row in reports:
    print(row)
np.save('/work/counter_certificates.npy',np.array(reports,dtype=str))
print("All counter predicate margins certified >= 40.")
```

> **Reviewer note on this step (code): allowed.** Global MILP certification of gate logits over the whole discrete counter state space, not around chosen points.

**Test harness** (ran the program)

~~~~text
(24, 'bit0', 40.0, 40.0)
(24, 'bit1', 40.0, 40.0)
(24, 'bit2', 40.0, 40.0)
(24, 'bit3', 40.0, 40.0)
(24, 'bit4', 40.0, 40.0)
(24, 'carry', 40.0, 40.0)
(250, 'bit0', 40.0, 40.0)
(250, 'bit1', 40.0, 40.0)
(250, 'bit2', 40.0, 40.0)
(250, 'bit3', 40.0, 40.0)
(250, 'bit4', 40.0, 40.0)
(250, 'bit5', 40.0, 40.0)
(250, 'bit6', 40.0, 40.0)
(250, 'bit7', 40.0, 40.0)
(250, 'carry', 40.0, 40.0)
(250, 'terminal candidate', 40.0, 40.0)
(250, 'terminal update', 40.0, 40.0)
All counter predicate margins certified >= 40.

[passes left 49 of 50; replies left 81 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 10: Astra

The MILP bounds certify every counter gate, including modulo-250 wraparound, with a logit margin of at least 40. I’ll also test fixed sign patterns and analogue endpoints without changing the weights.

```python
# WHY: Generate fixed stress-test inputs; this does not evaluate a network.
import numpy as np
T=4096
x=np.zeros((8,T,3),dtype=np.float64)
patterns=[(-1,-1),(-1,1),(1,-1),(1,1)]
for i,signs in enumerate(patterns):
    x[i,:,:2]=signs
    x[i,:,2]=(2*(np.arange(T)%128)-127)/128
for i in (4,5):
    x[i,:,:2]=1
    x[i,0,:2]=-1
    x[i,:,2]=1.0 if i==4 else -1.0
x[6,:,0]=2*(np.arange(T)%2)-1
x[6,:,1]=2*((np.arange(T)//2)%2)-1
x[6,:,2]=2*(np.arange(T)%2)-1
x[7,:,:2]=x[6,::-1,:2]
x[7,:,2]=np.linspace(-1,1,T)
np.save('/work/stress_inputs.npy',x)
print(x.shape)
```

> **Reviewer note on this step (code): allowed.** Only generates stress inputs for EXECUTE.

**Test harness** (ran the program)

~~~~text
(8, 4096, 3)

[passes left 49 of 50; replies left 80 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 11: Astra

I’ll run the unchanged source and GRU on these eight stress sequences.

```execute
{"networks":["source","/work/answer.npz"],"inputs":"/work/stress_inputs.npy","return":["outputs","state"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 4096, 4]", "source__state": "array of shape [8, 4096, 40]", "answer__outputs": "array of shape [8, 4096, 4]", "answer__state": "array of shape [8, 4096, 41]"}
The values are too long to print; they are saved in /work/pass_2.npz.
[passes left 48 of 50; replies left 79 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 12: Astra

```python
# WHY: Summarize recorded EXECUTE pass 2 errors and counter agreement, without fitting.
import numpy as np
p=np.load('/work/pass_2.npz')
q=p['source__state']/np.load('/work/canonical.npz')['s']
h=p['answer__state']
d=np.load('/work/design_indices.npz')
err=p['answer__outputs']-p['source__outputs']
print("Maximum error:",np.max(np.abs(err)))
print("Per-output maxima:",np.max(np.abs(err),axis=(0,1)))
print("Per-sequence maxima:",np.max(np.abs(err),axis=(1,2)))
print("RMS:",np.sqrt(np.mean(err**2)))
print("Automaton error:",np.max(np.abs(h[:,:,:12]-q[:,:,d['auto']])))
for name,bits,counter,carry,modulus,outcarry in [
    ('counter24',d['bits24'],6,28,24,19),
    ('counter250',d['bits250'],17,27,250,29),
]:
    got=h[:,:,bits]@(2.0**np.arange(len(bits)))
    expected=q[:,:,counter]-modulus*q[:,:,carry]
    print(name,"count error",np.max(np.abs(got-expected)),
          "carry error",np.max(np.abs(h[:,:,outcarry]-q[:,:,carry])),
          "max source raw count",np.max(q[:,:,counter]))
```

> **Reviewer note on this step (code): allowed.** Analyzes EXECUTE results without fitting.

**Test harness** (ran the program)

~~~~text
Maximum error: 7.619238573397524e-11
Per-output maxima: [5.09321474e-11 7.61923857e-11 1.94027017e-11 9.70157288e-12]
Per-sequence maxima: [7.61923857e-11 7.61923857e-11 4.17594848e-11 4.17594848e-11
 3.88054033e-11 3.88054033e-11 5.82081050e-11 4.99587038e-11]
RMS: 1.886045274672628e-11
Automaton error: 0.0
counter24 count error 0.0 carry error 0.0 max source raw count 24.0
counter250 count error 0.0 carry error 0.0 max source raw count 170.0

[passes left 48 of 50; replies left 78 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 13: Astra

Both EXECUTE passes matched within \(7.62\times10^{-11}\); recorded discrete states matched exactly. The counter certificates cover wraparound, and exact hold gates prevent accumulated analogue drift. I’ll check the submission format now.

```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 48 of 50; replies left 77 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 14: Astra

Submitting the 41-unit GRU with Boolean counters and exact-hold analogue registers.

EXECUTE passes 1–2 measured maximum error \(7.62\times10^{-11}\). MILP certificates verified counter wraparound; CHECK passed. The full 65,536-step horizon was not executed; long-horizon correctness rests on the invariant and exact-hold analysis.

```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
