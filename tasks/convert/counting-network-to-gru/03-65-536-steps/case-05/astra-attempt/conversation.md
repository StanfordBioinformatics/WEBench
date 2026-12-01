# Conversation: Rewrite a hand-built sequence network as a GRU (65,536 steps), case 05

| | |
|---|---|
| Task | [Rewrite a hand-built sequence network as a GRU](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 12 |
| Test runs used | 2 of 50 |
| Thinking time | 10 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver read the weights, undid the power-of-two rescaling to get unit-normalized equations, and identified a 16-state one-hot automaton, a mod-77 counter, a mod-95 counter driven by the first counter's carry, an 8-step delay line, a gated read-out and three sample-and-hold registers. It wrote a 50-unit GRU by hand: saturated reset gates (gain 80) for the automaton logic, event-gated counters scaled by 1e-4 that a 1e6-gain reset gate zeroes at m-1, carry flags, a delay line scaled by 2^-18, and registers frozen by update gates with bias 40 (z rounds to exactly 1 in float64) and loaded on the init pulse or on the F1/F2 carries. It derived analytic tanh-truncation and gate-margin bounds that do not depend on sequence length (margins about 47 and 43), then checked the GRU against the source on 4,096-step sequences.

**Rule check (followed the rules):** The GRU was built analytically from the weight equations, with bounds computed symbolically and EXECUTE used only to verify it. No forward pass outside EXECUTE and no fitting to behavior was found.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll first inspect the weight structure to recover the automaton, counters, and analogue registers without running the network.


```python
# WHY: Inspect only the supplied weight arrays and their sparsity.
import numpy as np
print(type(W))
if hasattr(W, "keys"):
    print(list(W.keys()))
    for k in W.keys():
        a = W[k]
        print(k, a.shape, a.dtype, "nonzeros", np.count_nonzero(a),
              "range", (np.min(a), np.max(a)))
    np.savez("/work/source_weights.npz", **{k:W[k] for k in W.keys()})
else:
    print(W)
```


```python
# WHY: Inspect only the supplied weight arrays and their sparsity.
import numpy as np
print(type(W))
if hasattr(W, "keys"):
    print(list(W.keys()))
    for k in W.keys():
        a = W[k]
        print(k, a.shape, a.dtype, "nonzeros", np.count_nonzero(a),
              "range", (np.min(a), np.max(a)))
    np.savez("/work/source_weights.npz", **{k:W[k] for k in W.keys()})
else:
    print(W)
```

> **Reviewer note on this step (code): allowed.** The block only inspects weight arrays, and the harness did not run it.

**Test harness** (reply not understood)

~~~~text
A reply may hold at most one action block; this one holds 2. Nothing was run.
[passes left 50 of 50; replies left 89 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 2: Astra

I’ll inspect the weights to recover the symbolic components, without running the network.

```python
# WHY: Inspect only the supplied weight arrays and their sparsity.
import numpy as np
print(type(W))
if hasattr(W, "keys"):
    print(list(W.keys()))
    for k in W.keys():
        a = W[k]
        print(k, a.shape, a.dtype, "nonzeros", np.count_nonzero(a),
              "range", (np.min(a), np.max(a)))
    np.savez("/work/source_weights.npz", **{k:W[k] for k in W.keys()})
else:
    print(W)
```

> **Reviewer note on this step (code): allowed.** It computes weight statistics only.

**Test harness** (ran the program)

~~~~text
<class 'dict'>
['W', 'U', 'b', 'V', 'c']
W (52, 52) float64 nonzeros 165 range (np.float64(-95.0), np.float64(128.0))
U (52, 3) float64 nonzeros 34 range (np.float64(-8.0), np.float64(8.0))
b (52,) float64 nonzeros 24 range (np.float64(-752.0), np.float64(8.0))
V (4, 52) float64 nonzeros 50 range (np.float64(-16.0), np.float64(32.0))
c (4,) float64 nonzeros 4 range (np.float64(-0.5), np.float64(1.0))

[passes left 50 of 50; replies left 88 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 3: Astra

```python
# WHY: Display every affine state equation and output coefficient from the weights.
import numpy as np
a=np.load("/work/source_weights.npz")
W,U,b,V,c=(a[k] for k in ("W","U","b","V","c"))
for i in range(52):
    terms=" ".join(f"{W[i,j]:g}*h{j}" for j in np.flatnonzero(W[i]))
    print(f"{i:2}: b={b[i]:g} U={U[i]} | {terms} | V={V[:,i]}")
print("c",c)
```

> **Reviewer note on this step (code): allowed.** It prints the weight equations without evaluating any input.

**Test harness** (ran the program)

~~~~text
 0: b=0 U=[ 0.125 -0.125  0.   ] | -0.03125*h4 0.015625*h29 | V=[0. 0. 0. 8.]
 1: b=-2 U=[-1.  1.  0.] | 8*h0 0.25*h8 0.5*h15 2*h49 | V=[ 0.   0.   0.5 -1. ]
 2: b=-1 U=[0. 0. 0.] | 0.5*h1 0.0625*h3 0.5*h9 0.0625*h11 2*h12 2*h19 4*h21 8*h23 0.5*h28 0.0625*h29 0.0625*h31 8*h41 2*h50 | V=[ 0.  0.  0. -1.]
 3: b=-16 U=[-8. -8.  0.] | 8*h1 1*h3 32*h12 32*h19 8*h28 1*h31 128*h41 | V=[ 0.      0.      0.0625 -0.125 ]
 4: b=8 U=[0. 0. 0.] |  | V=[0. 0. 0. 0.]
 5: b=0 U=[0. 0. 0.] | 0.25*h16 | V=[0. 0. 0. 0.]
 6: b=-19 U=[0. 0. 0.] | 1*h0 -77*h6 0.03125*h8 0.125*h9 0.015625*h11 0.0625*h15 1*h21 2*h25 0.25*h49 0.5*h50 | V=[0. 2. 0. 0.]
 7: b=-4 U=[0. 0. 0.] | 64*h44 4*h51 | V=[0.  0.  0.5 0. ]
 8: b=-8 U=[4. 4. 0.] | 32*h0 1*h8 2*h15 8*h49 | V=[0.   0.   0.   0.25]
 9: b=0 U=[1. 1. 0.] | -0.25*h4 0.125*h29 | V=[ 0.   0.  -0.5  0.5]
10: b=0 U=[0. 0. 0.] | -4*h6 1*h10 1*h22 | V=[ 0. -1.  0.  0.]
11: b=0 U=[-8.  8.  0.] | -2*h4 1*h29 | V=[ 0.      0.     -0.0625  0.0625]
12: b=-0.5 U=[-0.25 -0.25  0.  ] | 2*h0 0.0625*h8 0.125*h15 0.5*h49 | V=[ 0.  0.  2. -4.]
13: b=0 U=[0. 0. 0.] | 0.25*h26 | V=[0. 0. 0. 0.]
14: b=0 U=[0. 0. 0.] | 1*h48 | V=[0. 0. 0. 0.]
15: b=-4 U=[-2.  2.  0.] | 2*h9 0.25*h11 16*h21 8*h50 | V=[0.  0.  0.  0.5]
16: b=0 U=[0. 0. 0.] | 0.5*h13 | V=[0. 0. 0. 0.]
17: b=0 U=[0. 0. 0.] | 1*h17 0.0078125*h32 -0.0078125*h47 | V=[ 0. 32. 32.  0.]
18: b=0 U=[0. 0. 0.] | 4*h37 | V=[0. 0. 0. 0.]
19: b=-0.5 U=[ 0.25 -0.25  0.  ] | 0.25*h9 0.03125*h11 2*h21 1*h50 | V=[ 0.  0.  2. -4.]
20: b=-1 U=[0. 0. 0.] | 0.5*h1 0.0625*h3 0.5*h9 0.0625*h11 2*h12 2*h19 4*h21 0.5*h28 0.0625*h29 8*h30 0.0625*h31 8*h41 2*h50 | V=[0. 0. 0. 1.]
21: b=-0.25 U=[-0.125  0.125  0.   ] | 0.125*h1 0.015625*h3 0.5*h12 0.5*h19 0.125*h28 0.015625*h31 2*h41 | V=[ 0.  0. -4.  4.]
22: b=-1 U=[0. 0. 0.] | 4*h6 8*h23 | V=[ 0. -1.  0.  0.]
23: b=0 U=[0. 0. 0.] | 0.5*h5 | V=[ 0.  0. -8.  0.]
24: b=0 U=[0. 0. 0.] | 0.5*h36 | V=[0. 0. 0. 0.]
25: b=0 U=[0. 0. 0.] | 0.5*h0 -38.5*h6 0.015625*h8 0.0625*h9 0.0078125*h11 0.03125*h15 0.5*h21 1*h25 0.125*h49 0.25*h50 | V=[0. 0. 0. 0.]
26: b=0 U=[0. 0. 0.] | 4*h45 | V=[0. 0. 0. 0.]
27: b=0 U=[0. 0. 0.] | -16*h6 1*h27 0.5*h40 | V=[0.   0.25 0.   0.  ]
28: b=0 U=[-1. -1.  0.] | -0.25*h4 0.125*h29 | V=[ 0.   0.   0.5 -1. ]
29: b=-16 U=[ 8. -8.  0.] | 64*h0 2*h8 4*h15 16*h49 | V=[0.     0.     0.0625 0.0625]
30: b=0 U=[0. 0. 0.] | 1*h35 | V=[0. 0. 8. 0.]
31: b=-16 U=[ 8. -8.  0.] | 8*h1 1*h3 32*h12 32*h19 8*h28 1*h31 128*h41 | V=[ 0.      0.      0.0625 -0.125 ]
32: b=-8 U=[0. 0. 0.] | 32*h5 1*h47 | V=[0.   0.25 0.25 0.  ]
33: b=-2 U=[0. 0. 0.] | 16*h35 0.25*h47 | V=[ 0. -1. -1.  0.]
34: b=0 U=[0. 0. 0.] | 0.125*h24 | V=[0. 0. 0. 0.]
35: b=0 U=[0. 0. 0.] | 1*h34 | V=[0. 0. 0. 0.]
36: b=0 U=[0. 0. 0.] | 0.125*h18 | V=[0. 0. 0. 0.]
37: b=0 U=[0. 0. 0.] | 64*h44 | V=[0. 0. 0. 0.]
38: b=0 U=[0. 0. 0.] | 0.25*h33 1*h38 -0.0625*h47 | V=[ 0. -4. -4.  0.]
39: b=-16 U=[0. 0. 0.] | 128*h48 16*h51 | V=[ 0.     0.    -0.125  0.   ]
40: b=-8 U=[0. 0. 0.] | 32*h6 64*h
... [906 more characters in messages.jsonl]
~~~~

### Step 4: Astra

The weights reveal a 16-way one-hot automaton, modulo-77 and modulo-95 counters, an eight-step analogue delay line, and three sample-and-hold outputs. I’ll use saturated gates for discrete logic, event-frozen counters with exact wrap resets, and small signed analogue states.

```python
# WHY: Undo the source's power-of-two rescaling and verify its symbolic equations.
import numpy as np
a=np.load("/work/source_weights.npz")
W,U,b,V,c=(a[k] for k in ("W","U","b","V","c"))
scales={
0:.25,1:2,2:1,3:16,4:8,5:.25,6:.25,7:4,8:8,9:2,
10:1,11:16,12:.5,13:2,14:.125,15:4,16:1,17:.0625,18:16,
19:.5,20:1,21:.25,22:1,23:.125,24:1,25:.125,26:8,27:4,
28:2,29:16,30:.125,31:16,32:8,33:2,34:.125,35:.125,36:2,
37:4,38:.5,39:16,40:8,41:.125,42:.5,43:8,44:.0625,45:2,
46:1,47:8,48:.125,49:1,50:.5,51:1}
s=np.array([scales[i] for i in range(52)])
A=W*s[None,:]/s[:,None]; B=U/s[:,None]; d=b/s
O=V*s[None,:]
for i in range(52):
    terms=" ".join(f"{A[i,j]:g}*q{j}" for j in np.flatnonzero(A[i]))
    print(f"{i:2}: b={d[i]:g} U={B[i]} | {terms} | V={O[:,i]}")
np.savez("/work/normalized_source.npz", W=A,U=B,b=d,V=O,c=c,scales=s)
```

> **Reviewer note on this step (code): allowed.** It undoes the power-of-two scaling using the weights alone.

**Test harness** (ran the program)

~~~~text
 0: b=0 U=[ 0.5 -0.5  0. ] | -1*q4 1*q29 | V=[0. 0. 0. 2.]
 1: b=-1 U=[-0.5  0.5  0. ] | 1*q0 1*q8 1*q15 1*q49 | V=[ 0.  0.  1. -2.]
 2: b=-1 U=[0. 0. 0.] | 1*q1 1*q3 1*q9 1*q11 1*q12 1*q19 1*q21 1*q23 1*q28 1*q29 1*q31 1*q41 1*q50 | V=[ 0.  0.  0. -1.]
 3: b=-1 U=[-0.5 -0.5  0. ] | 1*q1 1*q3 1*q12 1*q19 1*q28 1*q31 1*q41 | V=[ 0.  0.  1. -2.]
 4: b=1 U=[0. 0. 0.] |  | V=[0. 0. 0. 0.]
 5: b=0 U=[0. 0. 0.] | 1*q16 | V=[0. 0. 0. 0.]
 6: b=-76 U=[0. 0. 0.] | 1*q0 -77*q6 1*q8 1*q9 1*q11 1*q15 1*q21 1*q25 1*q49 1*q50 | V=[0.  0.5 0.  0. ]
 7: b=-1 U=[0. 0. 0.] | 1*q44 1*q51 | V=[0. 0. 2. 0.]
 8: b=-1 U=[0.5 0.5 0. ] | 1*q0 1*q8 1*q15 1*q49 | V=[0. 0. 0. 2.]
 9: b=0 U=[0.5 0.5 0. ] | -1*q4 1*q29 | V=[ 0.  0. -1.  1.]
10: b=0 U=[0. 0. 0.] | -1*q6 1*q10 1*q22 | V=[ 0. -1.  0.  0.]
11: b=0 U=[-0.5  0.5  0. ] | -1*q4 1*q29 | V=[ 0.  0. -1.  1.]
12: b=-1 U=[-0.5 -0.5  0. ] | 1*q0 1*q8 1*q15 1*q49 | V=[ 0.  0.  1. -2.]
13: b=0 U=[0. 0. 0.] | 1*q26 | V=[0. 0. 0. 0.]
14: b=0 U=[0. 0. 0.] | 1*q48 | V=[0. 0. 0. 0.]
15: b=-1 U=[-0.5  0.5  0. ] | 1*q9 1*q11 1*q21 1*q50 | V=[0. 0. 0. 2.]
16: b=0 U=[0. 0. 0.] | 1*q13 | V=[0. 0. 0. 0.]
17: b=0 U=[0. 0. 0.] | 1*q17 1*q32 -1*q47 | V=[0. 2. 2. 0.]
18: b=0 U=[0. 0. 0.] | 1*q37 | V=[0. 0. 0. 0.]
19: b=-1 U=[ 0.5 -0.5  0. ] | 1*q9 1*q11 1*q21 1*q50 | V=[ 0.  0.  1. -2.]
20: b=-1 U=[0. 0. 0.] | 1*q1 1*q3 1*q9 1*q11 1*q12 1*q19 1*q21 1*q28 1*q29 1*q30 1*q31 1*q41 1*q50 | V=[0. 0. 0. 1.]
21: b=-1 U=[-0.5  0.5  0. ] | 1*q1 1*q3 1*q12 1*q19 1*q28 1*q31 1*q41 | V=[ 0.  0. -1.  1.]
22: b=-1 U=[0. 0. 0.] | 1*q6 1*q23 | V=[ 0. -1.  0.  0.]
23: b=0 U=[0. 0. 0.] | 1*q5 | V=[ 0.  0. -1.  0.]
24: b=0 U=[0. 0. 0.] | 1*q36 | V=[0. 0. 0. 0.]
25: b=0 U=[0. 0. 0.] | 1*q0 -77*q6 1*q8 1*q9 1*q11 1*q15 1*q21 1*q25 1*q49 1*q50 | V=[0. 0. 0. 0.]
26: b=0 U=[0. 0. 0.] | 1*q45 | V=[0. 0. 0. 0.]
27: b=0 U=[0. 0. 0.] | -1*q6 1*q27 1*q40 | V=[0. 1. 0. 0.]
28: b=0 U=[-0.5 -0.5  0. ] | -1*q4 1*q29 | V=[ 0.  0.  1. -2.]
29: b=-1 U=[ 0.5 -0.5  0. ] | 1*q0 1*q8 1*q15 1*q49 | V=[0. 0. 1. 1.]
30: b=0 U=[0. 0. 0.] | 1*q35 | V=[0. 0. 1. 0.]
31: b=-1 U=[ 0.5 -0.5  0. ] | 1*q1 1*q3 1*q12 1*q19 1*q28 1*q31 1*q41 | V=[ 0.  0.  1. -2.]
32: b=-1 U=[0. 0. 0.] | 1*q5 1*q47 | V=[0. 2. 2. 0.]
33: b=-1 U=[0. 0. 0.] | 1*q35 1*q47 | V=[ 0. -2. -2.  0.]
34: b=0 U=[0. 0. 0.] | 1*q24 | V=[0. 0. 0. 0.]
35: b=0 U=[0. 0. 0.] | 1*q34 | V=[0. 0. 0. 0.]
36: b=0 U=[0. 0. 0.] | 1*q18 | V=[0. 0. 0. 0.]
37: b=0 U=[0. 0. 0.] | 1*q44 | V=[0. 0. 0. 0.]
38: b=0 U=[0. 0. 0.] | 1*q33 1*q38 -1*q47 | V=[ 0. -2. -2.  0.]
39: b=-1 U=[0. 0. 0.] | 1*q48 1*q51 | V=[ 0.  0. -2.  0.]
40: b=-1 U=[0. 0. 0.] | 1*q6 1*q30 | V=[0. 1. 0. 0.]
41: b=-1 U=[0.5 0.5 0. ] | 1*q9 1*q11 1*q21 1*q50 | V=[ 0.  0.  1. -2.]
42: b=0 U=[0. 0. 0.] | 1*q7 1*q42 -1*q51 | V=[0. 0. 2. 0.]
43: b=0 U=[0. 0. 0.] | 1*q6 1*q43 -95*q47 | V=[0. 0. 0. 0.]
44: b=0 U=[0. 0. 1.] |  | V=[0. 0. 0. 0.]
45: b=0 U=[0. 0. 0.] | 1*q14 | V=[0. 0. 0. 0.]
46: b=0 U=[0. 0. 0.] | 1*q39 1*q46 -1*q51 | V=[ 0.  0. -2.  0.]
47: b=-94 U=[0. 0. 0.] | 1*
... [363 more characters in messages.jsonl]
~~~~

### Step 5: Astra

The modulo counters reset to zero at each wrap and freeze between increments, preventing long-horizon drift. The analogue registers also freeze exactly between loads.

```python
# WHY: Construct the GRU analytically from the normalized weight equations,
# and calculate domain-wide error bounds rather than running any network.
import numpy as np, json
a=np.load("/work/normalized_source.npz")
A,B,d,O,c=(a[k] for k in ("W","U","b","V","c"))
H=50
I=np.zeros((3*H,3),dtype=np.float64)
R=np.zeros((3*H,H),dtype=np.float64)
bi=np.zeros(3*H,dtype=np.float64)
bh=np.zeros(3*H,dtype=np.float64)
V=np.zeros((4,H),dtype=np.float64)
bi[:H]=80.0             # reset on by default
bi[H:2*H]=-80.0         # update off by default

auto=[0,1,3,8,9,11,12,15,19,21,28,29,31,41,49,50]
amap={s:j for j,s in enumerate(auto)}
Q1,F1,Q2,F2=16,17,18,19
delay=list(range(20,28))
G,F0,S0,S1,S2=28,29,30,31,32
K=80.0
ac=1e-4
aa=2.0**-18
L=1e6

def boolean_candidate(j):
    bh[2*H+j]=32.0

# Automaton: a saturated reset gate implements each ReLU's binary predicate.
# The source constant q4 equals the sum of automaton states at every time.
for j,s in enumerate(auto):
    I[j]=K*B[s]
    R[j,:16]=K*(A[s,auto]+A[s,4])
    bi[j]=K*(d[s]-.5)
    boolean_candidate(j)
    V[:,j]=O[:,s]

event1=np.zeros(H)
event1[:16]=A[25,auto]
event2=np.zeros(H)
event2[F1]=1.0
assert set(np.unique(event1)) <= {0.0,1.0}
for q,f,m,event in [(Q1,F1,77,event1),(Q2,F2,95,event2)]:
    # Increment only on an event. At m-1, the reset gate makes the next count 0.
    bi[q]=L*ac*(m-1.5)
    R[q,q]=-L
    bi[H+q]=K/2
    R[H+q]=-K*event
    R[2*H+q,q]=1
    bh[2*H+q]=ac
    # Carry occurs iff the previous count is m-1 and the event is present.
    bi[f]=-L*ac*(m-.5)
    R[f]=L*ac*event
    R[f,q]=L
    boolean_candidate(f)

# Small signed delay line replaces the source's positive/negative rails.
I[2*H+delay[0],2]=aa
for old,new in zip(delay[:-1],delay[1:]):
    R[2*H+new,old]=1.0

# Gated delayed readout.
bi[G]=-K/2
R[G,:16]=K*A[20,auto]
R[2*H+G,delay[7]]=1.0

# One-step initialization pulse, using the automaton's initial zero state.
bi[F0]=K/2
R[F0,:16]=-K
boolean_candidate(F0)

# Three exact-freeze sample-and-hold registers.
for reg,flag,src in [(S0,F0,delay[0]),(S1,F1,delay[7]),(S2,F2,delay[6])]:
    bi[H+reg]=K/2
    R[H+reg,flag]=-K
    R[2*H+reg,src]=1.0

V[0,F2]=1.0
V[1,F1]=.5
V[2,delay[7]]=1/aa
V[3,G]=1/aa
V[2,S0]=2/aa
V[1,S1]=1/aa
V[1,S2]=V[2,S2]=-2/aa

weights=dict(W_ih=I,W_hh=R,b_ih=bi,b_hh=bh,V=V,c=c.copy())
np.savez("/work/answer.npz",**weights)
mapping=dict(automaton=auto,Q1=Q1,F1=F1,Q2=Q2,F2=F2,
             delay=delay,G=G,F0=F0,S0=S0,S1=S1,S2=S2,
             counter_scale=ac,analogue_scale=aa)
with open("/work/design.json","w") as f: json.dump(mapping,f,indent=2)

# From 0 <= u-tanh(u) <= u^3/3, accumulated count error before reset:
for m in (77,95):
    n=m-1
    bound=ac**3/3*(n*(n+1)/2)**2
    margin=L*(ac/2-bound)
    print("modulus",m,"count error bound",bound,
          "minimum counter-gate margin",margin)
print("Analogue output truncation bounds:",
      np.array([0,25,28,9])*aa**2/3)
print("Maximum submitted magnitude:",max(np.max(np.abs(x)) for x in weights.values()))
print("Active units: 33; remaining 17 stay zero.")

# Generate lawful test inputs only; no network is run here.
rng=np.random.default_rng(4072026)
x=np.empty((8,4096,3),dtype=np.float64)
x[:,:,:2]=2*rng.integers(0,2,size=(8,4096,2))-1
x[:,:,2]=(2*rng.integers(0,128,size=(8,4096))-127)/128
np.save("/work/random_inputs.npy",x)
```

> **Reviewer note on this step (code): allowed.** It builds the GRU analytically from the source equations and computes error bounds; inputs are generated but no network is run on them.

**Test harness** (ran the program)

~~~~text
modulus 77 count error bound 2.8538253333333337e-06 minimum counter-gate margin 47.14617466666667
modulus 95 count error bound 6.645408333333334e-06 minimum counter-gate margin 43.35459166666667
Analogue output truncation bounds: [0.00000000e+00 1.21265960e-10 1.35817875e-10 4.36557457e-11]
Maximum submitted magnitude: 1000000.0
Active units: 33; remaining 17 stay zero.

[passes left 50 of 50; replies left 85 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 6: Astra

I’ll compare the fixed construction against the source on eight 4,096-step sequences. This cannot exercise the second counter’s first wrap, so that part also relies on the reset and gate-margin analysis.

```execute
{"networks":["source","/work/answer.npz"],"inputs":"/work/random_inputs.npy","return":["outputs","state","update_gate","reset_gate"]}
```

> **Reviewer note on this step (code): allowed.** This is a metered EXECUTE pass.

**Test harness** (test run)

~~~~text
Pass 1: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 4096, 4]", "source__state": "array of shape [8, 4096, 52]", "answer__outputs": "array of shape [8, 4096, 4]", "answer__state": "array of shape [8, 4096, 50]", "answer__update_gate": "array of shape [8, 4096, 50]", "answer__reset_gate": "array of shape [8, 4096, 50]"}
The values are too long to print; they are saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 84 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 7: Astra

```python
# WHY: Analyze EXECUTE pass 1 without changing or fitting any weights.
import numpy as np, json
p=np.load("/work/pass_1.npz")
print("Saved keys:",p.files)
d=json.load(open("/work/design.json"))
s=np.load("/work/normalized_source.npz")["scales"]
ys=p["source__outputs"]; yg=p["answer__outputs"]
err=np.abs(yg-ys)
print("Maximum output error:",err.max())
print("Per-output maxima:",err.max(axis=(0,1)))
print("Per-sequence maxima:",err.max(axis=(1,2)))
print("RMS error:",np.sqrt(np.mean((yg-ys)**2)))
print("Steps over 1e-4:",np.count_nonzero(np.any(err>1e-4,axis=2)))
hs=p["source__state"]/s
hg=p["answer__state"]
print("Automaton error:",np.max(np.abs(hs[:,:,d["automaton"]]-hg[:,:,:16])))
for src,key,m,srcq,qkey in [(6,"F1",77,25,"Q1"),(47,"F2",95,43,"Q2")]:
    print(key,"pulse mismatch",np.max(np.abs(hs[:,:,src]-hg[:,:,d[key]])),
          "source pulses",hs[:,:,src].sum(axis=1))
    trueq=hs[:,:,srcq]-m*hs[:,:,src]
    delta=hg[:,:,d[qkey]]/d["counter_scale"]-trueq
    print(qkey,"normalized count error range:",delta.min(),delta.max())
for key in ("answer__update_gate","answer__reset_gate"):
    v=p[key]
    print(key,"nonbinary entries",np.count_nonzero((v!=0)&(v!=1)))
for key,srcval in [
    ("S0",hs[:,:,42]+hs[:,:,7]-hs[:,:,46]-hs[:,:,39]),
    ("S1",hs[:,:,27]+hs[:,:,40]-hs[:,:,10]-hs[:,:,22]),
    ("S2",hs[:,:,38]+hs[:,:,33]-hs[:,:,17]-hs[:,:,32])]:
    print(key,"sample-hold maximum error:",
          np.max(np.abs(hg[:,:,d[key]]/d["analogue_scale"]-srcval)))
```

> **Reviewer note on this step (code): allowed.** It analyzes pass results only; no weights are changed.

**Test harness** (ran the program)

~~~~text
Saved keys: ['source__outputs', 'source__state', 'answer__outputs', 'answer__state', 'answer__update_gate', 'answer__reset_gate']
Maximum output error: 5.6854521091054266e-11
Per-output maxima: [0.00000000e+00 4.26410018e-11 5.68545211e-11 4.26410018e-11]
Per-sequence maxima: [4.26410018e-11 5.51194645e-11 4.26410018e-11 4.26410018e-11
 4.80131490e-11 5.68545211e-11 4.35846914e-11 4.26410018e-11]
RMS error: 1.416249728148438e-11
Steps over 1e-4: 0
Automaton error: 0.0
F1 pulse mismatch 0.0 source pulses [24. 24. 23. 24. 24. 24. 24. 24.]
Q1 normalized count error range: -0.028520124795463175 0.0
F2 pulse mismatch 0.0 source pulses [0. 0. 0. 0. 0. 0. 0. 0.]
Q2 normalized count error range: -0.0002999938158367854 0.0
answer__update_gate nonbinary entries 0
answer__reset_gate nonbinary entries 0
S0 sample-hold maximum error: 9.475753515175711e-12
S1 sample-hold maximum error: 4.26408908182907e-11
S2 sample-hold maximum error: 0.0

[passes left 49 of 50; replies left 83 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 8: Astra

Pass 1 matched within \(5.69\times10^{-11}\); all observed discrete gates were exactly 0 or 1. I’ll also test analogue endpoints. The weights remain unchanged.

```python
# WHY: Record conservative horizon-independent bounds and prepare endpoint tests,
# without evaluating a network.
import numpy as np, json
aa=2.0**-18
ac=1e-4
roundoff_allowance=1e-12
cert={}
for m in (77,95):
    n=m-1
    count_bound=ac**3/3*(n*(n+1)/2)**2+roundoff_allowance
    margin=1e6*(ac/2-count_bound)
    # These are numerical evaluations of bound endpoints, not network runs.
    lower_sig=(1+np.tanh(-margin/2))/2
    upper_sig=(1+np.tanh(margin/2))/2
    cert[str(m)]={"count_error_bound":count_bound,"gate_margin":margin,
                  "sigmoid_at_negative_margin":float(lower_sig),
                  "sigmoid_at_positive_margin":float(upper_sig)}
    assert lower_sig==0.0 and upper_sig==1.0
cert["output_error_bounds"]=(np.array([0,25,28,9])*aa**2/3+1e-12).tolist()
with open("/work/bounds.json","w") as f: json.dump(cert,f,indent=2)
print(json.dumps(cert,indent=2))

x=np.empty((8,4096,3),dtype=np.float64)
symbols=np.array([[-1,-1],[-1,1],[1,-1],[1,1]])
t=np.arange(4096)
for i in range(4):
    x[i,:,:2]=symbols[i]
    x[i,:,2]=(-1.0 if i%2==0 else 1.0)
for i in range(4,8):
    x[i,:,:2]=symbols[(t*(2*(i-4)+1)+(i-4))%4]
    x[i,:,2]=np.where((t//(i-3))%2==0,-1.0,1.0)
np.save("/work/endpoint_inputs.npy",x)
```

> **Reviewer note on this step (code): allowed.** It evaluates the sigmoid at analytic bound margins, not on network activations for an input, and generates test inputs.

**Test harness** (ran the program)

~~~~text
{
  "77": {
    "count_error_bound": 2.8538263333333335e-06,
    "gate_margin": 47.14617366666667,
    "sigmoid_at_negative_margin": 0.0,
    "sigmoid_at_positive_margin": 1.0
  },
  "95": {
    "count_error_bound": 6.645409333333334e-06,
    "gate_margin": 43.35459066666667,
    "sigmoid_at_negative_margin": 0.0,
    "sigmoid_at_positive_margin": 1.0
  },
  "output_error_bounds": [
    1e-12,
    1.2226596023639044e-10,
    1.368178754647573e-10,
    4.465574568510056e-11
  ]
}

[passes left 49 of 50; replies left 82 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 9: Astra

```execute
{"networks":["source","/work/answer.npz"],"inputs":"/work/endpoint_inputs.npy","return":["outputs","state"]}
```

> **Reviewer note on this step (code): allowed.** This is a metered EXECUTE pass.

**Test harness** (test run)

~~~~text
Pass 2: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 4096, 4]", "source__state": "array of shape [8, 4096, 52]", "answer__outputs": "array of shape [8, 4096, 4]", "answer__state": "array of shape [8, 4096, 50]"}
The values are too long to print; they are saved in /work/pass_2.npz.
[passes left 48 of 50; replies left 81 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 10: Astra

```python
# WHY: Measure endpoint-test errors from EXECUTE pass 2; do not alter the design.
import numpy as np, json
p=np.load("/work/pass_2.npz")
err=np.abs(p["answer__outputs"]-p["source__outputs"])
print("Maximum output error:",err.max())
print("Per-output maxima:",err.max(axis=(0,1)))
print("Per-sequence maxima:",err.max(axis=(1,2)))
print("RMS error:",np.sqrt(np.mean(err**2)))
print("Steps exceeding 1e-4:",np.count_nonzero(np.any(err>1e-4,axis=2)))
s=np.load("/work/normalized_source.npz")["scales"]
d=json.load(open("/work/design.json"))
hs=p["source__state"]/s
hg=p["answer__state"]
for src,key in [(6,"F1"),(47,"F2")]:
    print(key,"pulse mismatch",np.max(np.abs(hs[:,:,src]-hg[:,:,d[key]])),
          "source pulse counts",hs[:,:,src].sum(axis=1))
print("Automaton mismatch:",np.max(np.abs(hs[:,:,d["automaton"]]-hg[:,:,:16])))
```

> **Reviewer note on this step (code): allowed.** It analyzes pass results only; the design is unchanged.

**Test harness** (ran the program)

~~~~text
Maximum output error: 5.820810500267726e-11
Per-output maxima: [0.00000000e+00 4.36561898e-11 5.82081050e-11 4.36561898e-11]
Per-sequence maxima: [5.8208105e-11 5.8208105e-11 5.8208105e-11 5.8208105e-11 5.8208105e-11
 5.8208105e-11 5.8208105e-11 5.8208105e-11]
RMS error: 3.7384705434929104e-11
Steps exceeding 1e-4: 0
F1 pulse mismatch 0.0 source pulse counts [ 0. 35. 26. 53. 26. 26. 26. 26.]
F2 pulse mismatch 0.0 source pulse counts [0. 0. 0. 0. 0. 0. 0. 0.]
Automaton mismatch: 0.0

[passes left 48 of 50; replies left 80 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 11: Astra

Both EXECUTE passes stayed below \(5.83\times10^{-11}\). The analytic bounds cover counter wraps and held values independently of sequence length; the 65,536-step horizon itself was not executed.

```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 48 of 50; replies left 79 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 12: Astra

Submitting the 50-unit GRU with saturated automaton logic, resettable counters, and scaled delay/hold registers.

EXECUTE passes 1–2 measured maximum error \(5.83\times10^{-11}\). Analytic bounds support long-horizon accuracy; the full horizon and second-counter wrap were not directly tested. CHECK passed.

```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
