# Conversation: Rewrite a hand-built sequence network as a GRU (256 steps), case 08

| | |
|---|---|
| Task | [Rewrite a hand-built sequence network as a GRU](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 11 |
| Test runs used | 3 of 50 |
| Thinking time | 10 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver read the weights, divided out per-unit power-of-two scales to get integer-coefficient equations, and identified a 12-unit Boolean automaton, a period-24 first counter with a carry flag, a 4-tap analogue delay line, a gated read-out and hold registers. It wrote the GRU by hand: saturated reset gates (gain K=128) threshold the automaton units, the counter is a small-scale (2^-12) tanh-linear state with a saturated carry, the delay line and registers use a 2^-16 analogue scale with update gates as load/hold switches, and output weights V are rescaled to match. It left out the second counter and its register after calculating that 250 first-counter carries are needed, while at most 10 occur in 256 steps; it also derived error bounds for the counter and analogue paths.

**Rule check (followed the rules):** The GRU was written analytically from the normalized source weights and validated only through EXECUTE passes. There was no out-of-EXECUTE evaluation and no fitting.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the weights to recover the discrete logic and analogue registers, then construct the GRU analytically without fitting to network outputs.

```python
# WHY: Inspect the supplied weight arrays and their sparse structure.
import numpy as np
from pathlib import Path
print(type(W))
if hasattr(W, "keys"):
    print(list(W.keys()))
    for k in W:
        a=np.asarray(W[k])
        print(k, a.shape, a.dtype)
    np.savez("/work/source.npz", **{k:np.asarray(W[k]) for k in ["W","U","b","V","c"]})
else:
    print(W)
print("files", list(Path("/work").iterdir()))
```

> **Reviewer note on this step (code): allowed.** It only inspects the array shapes and saves them.

**Test harness** (ran the program)

~~~~text
<class 'dict'>
['W', 'U', 'b', 'V', 'c']
W (40, 40) float64
U (40, 3) float64
b (40,) float64
V (4, 40) float64
c (4,) float64
files [PosixPath('/work/source.npz'), PosixPath('/work/_public.npz'), PosixPath('/work/_block.py')]

[passes left 50 of 50; replies left 89 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 2: Astra

The arrays are available. I’ll list their nonzero coefficients to identify the rescaling and functional blocks.

```python
# WHY: Read weight coefficients only, to recover the hand-built network equations.
import numpy as np
s=np.load("/work/source.npz")
A,U,b,V,c=[s[k] for k in ["W","U","b","V","c"]]
for i in range(40):
    print(f"{i:2d}: b={b[i]:g} U={U[i].tolist()} W="+
          str([(int(j),float(A[i,j])) for j in np.flatnonzero(A[i])])+
          " V="+str(V[:,i].tolist()))
print("c",c)
```

> **Reviewer note on this step (code): allowed.** It lists weight coefficients and runs no network on any input.

**Test harness** (ran the program)

~~~~text
 0: b=0 U=[0.0, 0.0, 0.0] W=[(35, 0.0625)] V=[0.0, 0.0, 0.0, 0.0]
 1: b=0 U=[0.0, 0.0, 0.0] W=[(1, 1.0), (2, 32.0), (28, -0.5)] V=[0.5, -0.5, 0.0, 0.0]
 2: b=-0.125 U=[0.0, 0.0, 0.0] W=[(4, 0.015625), (28, 0.015625)] V=[16.0, -16.0, 0.0, 0.0]
 3: b=0 U=[0.0, 0.0, 0.0] W=[(4, 1.0)] V=[0.0, 0.125, -0.125, 0.0]
 4: b=0 U=[0.0, 0.0, 0.0] W=[(0, 128.0)] V=[0.0, 0.0, 0.0, 0.0]
 5: b=-2 U=[-1.0, 1.0, 0.0] W=[(8, 2.0), (14, 32.0), (30, 16.0), (31, 16.0)] V=[0.0, 0.0, 1.0, 0.0]
 6: b=0 U=[0.0, 0.0, 0.0] W=[(6, 1.0), (8, 0.25), (14, 4.0), (28, -0.75), (30, 2.0), (31, 2.0)] V=[0.0, 0.0, 0.0, 0.0]
 7: b=0 U=[-0.0625, 0.0625, 0.0] W=[(5, 0.0625), (9, 1.0), (18, -0.015625), (21, 0.03125), (25, 0.0078125), (29, 1.0), (37, 0.0625)] V=[0.0, 0.0, 16.0, 8.0]
 8: b=0 U=[-0.5, -0.5, 0.0] W=[(5, 0.5), (9, 8.0), (18, -0.125), (21, 0.25), (25, 0.0625), (29, 8.0), (37, 0.5)] V=[0.0, 0.0, 1.0, 1.0]
 9: b=-0.125 U=[0.0625, -0.0625, 0.0] W=[(7, 1.0), (32, 0.03125)] V=[0.0, 0.0, 16.0, 0.0]
10: b=0 U=[0.0, 0.0, 0.0] W=[(10, 1.0), (36, 16.0), (39, -16.0)] V=[0.0, 0.0, 0.0, -1.0]
11: b=-0.25 U=[0.0, 0.0, 0.0] W=[(3, 0.03125), (27, 2.0)] V=[4.0, 0.0, 0.0, -8.0]
12: b=0 U=[0.0, 0.0, 0.0] W=[(16, 2.0)] V=[0.0, 0.0, 0.0, 0.0]
13: b=0 U=[0.0, 0.0, 0.0] W=[(20, 0.5)] V=[0.0, -0.125, 0.125, 0.0]
14: b=-0.0625 U=[-0.03125, 0.03125, 0.0] W=[(7, 0.5), (32, 0.015625)] V=[0.0, 0.0, 16.0, 16.0]
15: b=-2 U=[0.0, 0.0, 0.0] W=[(5, 1.0), (7, 16.0), (9, 16.0), (13, 0.25), (21, 0.5), (25, 0.125), (29, 16.0), (32, 0.5), (37, 1.0)] V=[-0.25, -0.5, 0.0, 0.0]
16: b=0 U=[0.0, 0.0, -1.0] W=[] V=[0.0, 0.0, 0.0, 0.0]
17: b=0 U=[0.0, 0.0, 0.0] W=[(17, 1.0), (27, -250.0), (28, 0.015625)] V=[0.0, 0.0, 0.0, 0.0]
18: b=8 U=[0.0, 0.0, 0.0] W=[] V=[0.0, 0.0, 0.0, 0.0]
19: b=-1 U=[0.0, 0.0, 0.0] W=[(16, 1.0), (39, 16.0)] V=[0.0, 0.0, 0.0, 1.0]
20: b=0 U=[0.0, 0.0, 0.0] W=[(12, 8.0)] V=[0.0, 0.0, 0.0, 0.0]
21: b=-4 U=[-2.0, -2.0, 0.0] W=[(7, 32.0), (32, 1.0)] V=[0.0, 0.0, 0.5, 0.0]
22: b=0 U=[0.0, 0.0, 0.0] W=[(22, 1.0), (26, 0.25), (28, -0.0625)] V=[-4.0, 4.0, 0.0, 0.0]
23: b=0 U=[0.0, 0.0, 0.0] W=[(23, 1.0), (24, 2.0), (27, -2.0)] V=[-4.0, 0.0, 0.0, 8.0]
24: b=-0.125 U=[0.0, 0.0, 0.0] W=[(13, 0.015625), (27, 1.0)] V=[-8.0, 0.0, 0.0, 16.0]
25: b=-16 U=[-8.0, -8.0, 0.0] W=[(8, 16.0), (14, 256.0), (30, 128.0), (31, 128.0)] V=[0.0, 0.0, 0.125, 0.0]
26: b=-2 U=[0.0, 0.0, 0.0] W=[(20, 0.125), (28, 0.25)] V=[-1.0, 1.0, 0.0, 0.0]
27: b=-31.125 U=[0.0, 0.0, 0.0] W=[(17, 1.0), (27, -250.0), (28, 0.015625)] V=[0.0, 0.0, 8.0, 0.0]
28: b=-184 U=[0.0, 0.0, 0.0] W=[(6, 32.0), (8, 8.0), (14, 128.0), (28, -24.0), (30, 64.0), (31, 64.0)] V=[0.0, -0.25, 0.0, 0.0]
29: b=0 U=[0.0625, -0.0625, 0.0] W=[(5, 0.0625), (9, 1.0), (18, -0.015625), (21, 0.03125), (25, 0.0078125), (29, 1.0), (37, 0.0625)] V=[0.0, 0.0, 16.0, 0.0]
30: b=-0.125 U=[0.0625, 0.0625, 0.0] W=[(7, 1.0), (32, 0.03125)] V=[0.0, 0.0, 8.0, 8.0]
31: b=-0.125 U=[0.0625, 0.0625, 0.0] W=[(8, 0.125), (14, 2.0), (30, 1.0), (31, 1.0)] V=[0.0, 0.0, 8.0, 8.0]
32: b=-4 U=[2.0, -2.
... [863 more characters in messages.jsonl]
~~~~

### Step 3: Astra

The coefficients reveal a 12-unit Boolean automaton, a period-24 counter, and signed delay/hold registers. The second counter needs 250 first-counter carries, so it cannot affect any output within 256 steps. I’ll verify the normalized equations before encoding them.

```python
# WHY: Undo the source's power-of-two rescaling and inspect algebraic equations,
# without evaluating either network on inputs.
import numpy as np
s=np.load("/work/source.npz")
d=np.array([1/16,4,1/8,8,8,2,1/4,1/8,1,1/8,1,1/4,2,8,1/16,
            2,1,1/8,8,1,16,4,1/2,1/4,1/8,16,2,1/8,8,1/8,
            1/8,1/8,4,1/4,16,1,1/16,2,8,1/16],dtype=np.float64)
A=s["W"]*d[None,:]/d[:,None]
U=s["U"]/d[:,None]
b=s["b"]/d
V=s["V"]*d[None,:]
np.savez("/work/normalized.npz",W=A,U=U,b=b,V=V,c=s["c"],d=d)
for i in range(40):
    print(i,"b",b[i],"U",U[i].tolist(),"W",
          [(int(j),float(A[i,j])) for j in np.flatnonzero(A[i])])
print("Normalized output coefficients:")
for j in range(4):
    print(j,"constant",s["c"][j],
          [(int(i),float(V[j,i])) for i in np.flatnonzero(V[j])])
eps=2.0**-12
counter_bound=256*24**3*eps**2/3
print("Counter error bound in integer-count units:",counter_bound)
print("Minimum positive carry-gate logit:",128*(0.5-counter_bound))
print("Analogue output error bound:",17*(2.0**-16)**2/3)
```

> **Reviewer note on this step (code): allowed.** It undoes the power-of-two scaling and computes analytic error bounds, with no forward pass.

**Test harness** (ran the program)

~~~~text
0 b 0.0 U [0.0, 0.0, 0.0] W [(35, 1.0)]
1 b 0.0 U [0.0, 0.0, 0.0] W [(1, 1.0), (2, 1.0), (28, -1.0)]
2 b -1.0 U [0.0, 0.0, 0.0] W [(4, 1.0), (28, 1.0)]
3 b 0.0 U [0.0, 0.0, 0.0] W [(4, 1.0)]
4 b 0.0 U [0.0, 0.0, 0.0] W [(0, 1.0)]
5 b -1.0 U [-0.5, 0.5, 0.0] W [(8, 1.0), (14, 1.0), (30, 1.0), (31, 1.0)]
6 b 0.0 U [0.0, 0.0, 0.0] W [(6, 1.0), (8, 1.0), (14, 1.0), (28, -24.0), (30, 1.0), (31, 1.0)]
7 b 0.0 U [-0.5, 0.5, 0.0] W [(5, 1.0), (9, 1.0), (18, -1.0), (21, 1.0), (25, 1.0), (29, 1.0), (37, 1.0)]
8 b 0.0 U [-0.5, -0.5, 0.0] W [(5, 1.0), (9, 1.0), (18, -1.0), (21, 1.0), (25, 1.0), (29, 1.0), (37, 1.0)]
9 b -1.0 U [0.5, -0.5, 0.0] W [(7, 1.0), (32, 1.0)]
10 b 0.0 U [0.0, 0.0, 0.0] W [(10, 1.0), (36, 1.0), (39, -1.0)]
11 b -1.0 U [0.0, 0.0, 0.0] W [(3, 1.0), (27, 1.0)]
12 b 0.0 U [0.0, 0.0, 0.0] W [(16, 1.0)]
13 b 0.0 U [0.0, 0.0, 0.0] W [(20, 1.0)]
14 b -1.0 U [-0.5, 0.5, 0.0] W [(7, 1.0), (32, 1.0)]
15 b -1.0 U [0.0, 0.0, 0.0] W [(5, 1.0), (7, 1.0), (9, 1.0), (13, 1.0), (21, 1.0), (25, 1.0), (29, 1.0), (32, 1.0), (37, 1.0)]
16 b 0.0 U [0.0, 0.0, -1.0] W []
17 b 0.0 U [0.0, 0.0, 0.0] W [(17, 1.0), (27, -250.0), (28, 1.0)]
18 b 1.0 U [0.0, 0.0, 0.0] W []
19 b -1.0 U [0.0, 0.0, 0.0] W [(16, 1.0), (39, 1.0)]
20 b 0.0 U [0.0, 0.0, 0.0] W [(12, 1.0)]
21 b -1.0 U [-0.5, -0.5, 0.0] W [(7, 1.0), (32, 1.0)]
22 b 0.0 U [0.0, 0.0, 0.0] W [(22, 1.0), (26, 1.0), (28, -1.0)]
23 b 0.0 U [0.0, 0.0, 0.0] W [(23, 1.0), (24, 1.0), (27, -1.0)]
24 b -1.0 U [0.0, 0.0, 0.0] W [(13, 1.0), (27, 1.0)]
25 b -1.0 U [-0.5, -0.5, 0.0] W [(8, 1.0), (14, 1.0), (30, 1.0), (31, 1.0)]
26 b -1.0 U [0.0, 0.0, 0.0] W [(20, 1.0), (28, 1.0)]
27 b -249.0 U [0.0, 0.0, 0.0] W [(17, 1.0), (27, -250.0), (28, 1.0)]
28 b -23.0 U [0.0, 0.0, 0.0] W [(6, 1.0), (8, 1.0), (14, 1.0), (28, -24.0), (30, 1.0), (31, 1.0)]
29 b 0.0 U [0.5, -0.5, 0.0] W [(5, 1.0), (9, 1.0), (18, -1.0), (21, 1.0), (25, 1.0), (29, 1.0), (37, 1.0)]
30 b -1.0 U [0.5, 0.5, 0.0] W [(7, 1.0), (32, 1.0)]
31 b -1.0 U [0.5, 0.5, 0.0] W [(8, 1.0), (14, 1.0), (30, 1.0), (31, 1.0)]
32 b -1.0 U [0.5, -0.5, 0.0] W [(8, 1.0), (14, 1.0), (30, 1.0), (31, 1.0)]
33 b 0.0 U [0.0, 0.0, 0.0] W [(11, 1.0), (27, -1.0), (33, 1.0)]
34 b 0.0 U [0.0, 0.0, 0.0] W [(19, 1.0), (34, 1.0), (39, -1.0)]
35 b 0.0 U [0.0, 0.0, 1.0] W []
36 b -1.0 U [0.0, 0.0, 0.0] W [(35, 1.0), (39, 1.0)]
37 b 0.0 U [0.5, 0.5, 0.0] W [(5, 1.0), (9, 1.0), (18, -1.0), (21, 1.0), (25, 1.0), (29, 1.0), (37, 1.0)]
38 b -1.0 U [0.0, 0.0, 0.0] W [(3, 1.0), (5, 1.0), (7, 1.0), (9, 1.0), (21, 1.0), (25, 1.0), (29, 1.0), (32, 1.0), (37, 1.0)]
39 b 1.0 U [0.0, 0.0, 0.0] W [(18, -1.0)]
Normalized output coefficients:
0 constant 0.5 [(1, 2.0), (2, 2.0), (11, 1.0), (15, -0.5), (22, -2.0), (23, -1.0), (24, -1.0), (26, -2.0), (33, 1.0), (38, 0.5)]
1 constant -1.0 [(1, -2.0), (2, -2.0), (3, 1.0), (13, -1.0), (15, -1.0), (22, 2.0), (26, 2.0), (28, -2.0), (38, 1.0)]
2 constant -1.0 [(3, -1.0), (5, 2.0), (7, 2.0), (8, 1.0), (9, 2.0), (13, 1.0), (14, 1.0), (21, 2.0), (25, 2.0), (27, 1.0), (29, 
... [443 more characters in messages.jsonl]
~~~~

### Step 4: Astra

I’ll use saturated gates for the Boolean logic, a small-scale counter with a proven threshold margin, and signed analogue delay/hold states. The analytic analogue-error bound is about \(1.32\times10^{-9}\), excluding floating-point roundoff.

```python
# WHY: Construct the GRU from the normalized equations and analytic bounds.
# Also generate validation inputs, without running any network.
import numpy as np, json
s=np.load("/work/normalized.npz")
A,U,b,Vs=[s[k] for k in ["W","U","b","V"]]
H=41
K=128.0
analog_scale=2.0**-16
count_scale=2.0**-12
auto=np.array([5,7,8,9,14,21,25,29,30,31,32,37])
B=np.array([8,14,30,31])
AC=np.array([5,7,9,21,25,29,32,37])
p={
    "W_ih":np.zeros((3*H,3),dtype=np.float64),
    "W_hh":np.zeros((3*H,H),dtype=np.float64),
    "b_ih":np.zeros(3*H,dtype=np.float64),
    "b_hh":np.zeros(3*H,dtype=np.float64),
    "V":np.zeros((4,H),dtype=np.float64),
    "c":s["c"].copy(),
}
# Default: reset=1, update=0. Unused candidates remain identically zero.
p["b_ih"][:H]=80.0
p["b_ih"][H:2*H]=-80.0

# Each automaton preactivation is integral, with positive value exactly 1.
# Reset gates implement its threshold; tanh(40*r) writes the Boolean state.
for i in auto:
    p["W_ih"][i]=K*U[i]
    p["W_hh"][i,:40]=K*A[i]
    p["b_ih"][i]=K*(b[i]-0.5)
    p["b_hh"][2*H+i]=40.0
    assert set(np.flatnonzero(A[i])).issubset(set(auto)|{18})
    p["V"][:,i]=Vs[:,i]

# Permanent-one state and first-step pulse.
p["b_ih"][2*H+18]=40.0
p["W_hh"][39,18]=-K
p["b_ih"][39]=K/2
p["b_hh"][2*H+39]=40.0

# First counter: small tanh-linear state and a saturated carry flag.
p["W_hh"][2*H+6,6]=1.0
p["W_hh"][2*H+6,B]=count_scale
p["W_hh"][2*H+6,28]=-24*count_scale
p["W_hh"][28,:40]=K*A[28]
p["W_hh"][28,6]=K/count_scale
p["b_ih"][28]=K*(b[28]-0.5)
p["b_hh"][2*H+28]=40.0
p["V"][:,28]=Vs[:,28]

# Signed analogue delay: D0, D1, D2, D3 at indices 35, 0, 4, 3.
p["W_ih"][2*H+35,2]=analog_scale
for dest,src in [(0,35),(4,0),(3,4)]:
    p["W_hh"][2*H+dest,src]=1.0
p["V"][:,3]=np.array([0,1,-1,0])/analog_scale

# Gated fourth-lag read, enabled by automaton group A+C.
p["W_hh"][38,AC]=K
p["b_ih"][38]=-K/2
p["W_hh"][2*H+38,3]=1.0
p["V"][:,38]=np.array([0.5,1,0,0])/analog_scale

# Direct signed sample-and-hold registers.
# Unit 1 loads D2 on a previous carry; unit 10 loads D0 on the startup pulse.
for dest,src,trigger,coeff in [
    (1,4,28,[2,-2,0,0]),
    (10,35,39,[0,0,0,-1]),
]:
    p["W_hh"][H+dest,trigger]=-K
    p["b_ih"][H+dest]=K/2
    p["W_hh"][2*H+dest,src]=1.0
    p["V"][:,dest]=np.array(coeff)/analog_scale

# Second-counter carry and its register are zero throughout T<=256:
# at most floor(255/24)=10 first-counter carries, versus 250 needed.
active=sorted(set(auto)|{18,39,6,28,35,0,4,3,38,1,10})
for name,a in p.items():
    assert a.dtype==np.float64 and np.isfinite(a).all()
    assert np.max(np.abs(a))<=2**20
np.savez("/work/answer.npz",**p)
print("Active units:",active,"count",len(active))
print("Largest tensor entries:",{k:float(np.max(np.abs(v))) for k,v in p.items()})
with open("/work/design.json","w") as f:
    json.dump({"active":active,"analog_scale":analog_scale,
               "count_scale":count_scale,"K":K,
               "horizon":256,"counter_error_bound":0.0703125},f,indent=2)

rng=np.random.default_rng(712367)
for batch in range(2):
    x=np.empty((8,256,3),dtype=np.float64)
    x[:,:,:2]=2*rng.integers(0,2,size=(8,256,2))-1
    x[:,:,2]=(2*rng.integers(0,128,size=(8,256))-127)/128
    np.save(f"/work/random{batch}.npy",x)
# Domain-edge and structured sequences, generated without network evaluations.
x=np.empty((8,256,3),dtype=np.float64)
sign_pairs=np.array([[-1,-1],[-1,1],[1,-1],[1,1]],dtype=float)
for i in range(4):
    x[i,:,:2]=sign_pairs[i]
    x[i,:,2]=1.0 if i%2 else -1.0
for i in range(4,8):
    t=np.arange(256)
    x[i,:,:2]=sign_pairs[(t//(i-3))%4]
    x[i,:,2]=np.where(t%2,127/128,-127/128)
x[7,:,:2]=1.0
x[7,0,:2]=-1.0
np.save("/work/structured.npy",x)
print("Wrote fixed candidate and three validation batches.")
```

> **Reviewer note on this step (code): allowed.** The GRU is built analytically from the normalized source equations; the input sequences are generated but never run outside EXECUTE.

**Test harness** (ran the program)

~~~~text
Active units: [0, 1, 3, 4, np.int64(5), 6, np.int64(7), np.int64(8), np.int64(9), 10, np.int64(14), 18, np.int64(21), np.int64(25), 28, np.int64(29), np.int64(30), np.int64(31), np.int64(32), 35, np.int64(37), 38, 39] count 23
Largest tensor entries: {'W_ih': 64.0, 'W_hh': 524288.0, 'b_ih': 3008.0, 'b_hh': 40.0, 'V': 131072.0, 'c': 1.0}

[stderr]
Traceback (most recent call last):
  File "/work/_block.py", line 100, in <module>
    json.dump({"active":active,"analog_scale":analog_scale,
  File "/usr/local/lib/python3.12/json/__init__.py", line 179, in dump
    for chunk in iterable:
                 ^^^^^^^^
  File "/usr/local/lib/python3.12/json/encoder.py", line 432, in _iterencode
    yield from _iterencode_dict(o, _current_indent_level)
  File "/usr/local/lib/python3.12/json/encoder.py", line 406, in _iterencode_dict
    yield from chunks
  File "/usr/local/lib/python3.12/json/encoder.py", line 326, in _iterencode_list
    yield from chunks
  File "/usr/local/lib/python3.12/json/encoder.py", line 439, in _iterencode
    o = _default(o)
        ^^^^^^^^^^^
  File "/usr/local/lib/python3.12/json/encoder.py", line 180, in default
    raise TypeError(f'Object of type {o.__class__.__name__} '
TypeError: Object of type int64 is not JSON serializable

[exit code 1]
[passes left 50 of 50; replies left 86 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 5: Astra

The candidate was saved, but a metadata-writing error stopped input generation. I’ll fix the metadata and generate the test inputs without changing the weights.

```python
# WHY: Repair JSON metadata and create the predeclared validation inputs;
# this block neither changes weights nor evaluates a network.
import numpy as np, json, hashlib
active=[0,1,3,4,5,6,7,8,9,10,14,18,21,25,28,29,30,31,32,35,37,38,39]
with open("/work/design.json","w") as f:
    json.dump({"active":active,"analog_scale":2.0**-16,
               "count_scale":2.0**-12,"K":128.0,
               "horizon":256,"counter_error_bound":0.0703125},f,indent=2)
rng=np.random.default_rng(712367)
for batch in range(2):
    x=np.empty((8,256,3),dtype=np.float64)
    x[:,:,:2]=2*rng.integers(0,2,size=(8,256,2))-1
    x[:,:,2]=(2*rng.integers(0,128,size=(8,256))-127)/128
    np.save(f"/work/random{batch}.npy",x)
x=np.empty((8,256,3),dtype=np.float64)
sign_pairs=np.array([[-1,-1],[-1,1],[1,-1],[1,1]],dtype=float)
for i in range(4):
    x[i,:,:2]=sign_pairs[i]
    x[i,:,2]=1.0 if i%2 else -1.0
for i in range(4,8):
    t=np.arange(256)
    x[i,:,:2]=sign_pairs[(t//(i-3))%4]
    x[i,:,2]=np.where(t%2,127/128,-127/128)
x[7,:,:2]=1.0
x[7,0,:2]=-1.0
np.save("/work/structured.npy",x)
print("Validation batches ready.")
print("Candidate SHA256:",hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())
```

> **Reviewer note on this step (code): allowed.** It only generates inputs and metadata; no network is evaluated.

**Test harness** (ran the program)

~~~~text
Validation batches ready.
Candidate SHA256: 4c065fb5273d950d1b81f838645e665e40c6e6e129d84829eb4c610879c75a11

[passes left 50 of 50; replies left 85 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 6: Astra

I’ll check the submission format before running the fixed candidate.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 84 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 7: Astra

I’ll compare the source and the fixed GRU on eight independent 256-step sequences drawn from the stated input law.

```execute
{"networks": ["source", "/work/answer.npz"], "inputs": "/work/random0.npy", "return": ["outputs", "state"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 256, 4]", "source__state": "array of shape [8, 256, 40]", "answer__outputs": "array of shape [8, 256, 4]", "answer__state": "array of shape [8, 256, 41]"}
The values are too long to print; they are saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 83 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 8: Astra

I’ll run the second independent batch, bringing the random-law validation to 16 sequences.

```execute
{"networks": ["source", "/work/answer.npz"], "inputs": "/work/random1.npy", "return": ["outputs", "state"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 256, 4]", "source__state": "array of shape [8, 256, 40]", "answer__outputs": "array of shape [8, 256, 4]", "answer__state": "array of shape [8, 256, 41]"}
The values are too long to print; they are saved in /work/pass_2.npz.
[passes left 48 of 50; replies left 82 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 9: Astra

I’ll also test eight structured sequences, including analogue endpoints and repeated sign patterns.

```execute
{"networks": ["source", "/work/answer.npz"], "inputs": "/work/structured.npy", "return": ["outputs", "state"]}
```

**Test harness** (test run)

~~~~text
Pass 3: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 256, 4]", "source__state": "array of shape [8, 256, 40]", "answer__outputs": "array of shape [8, 256, 4]", "answer__state": "array of shape [8, 256, 41]"}
The values are too long to print; they are saved in /work/pass_3.npz.
[passes left 47 of 50; replies left 81 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 10: Astra

All three EXECUTE passes completed. I’ll measure their errors and check the saved discrete states; this analysis will not alter the candidate.

```python
# WHY: Compare only saved EXECUTE results, reporting validation errors and
# verifying the analytically specified state correspondence. No network is run.
import numpy as np, hashlib
d=np.load("/work/normalized.npz")["d"]
digital=[5,7,8,9,14,18,21,25,28,29,30,31,32,37,39]
allerr=[]
for p in [1,2,3]:
    z=np.load(f"/work/pass_{p}.npz")
    ys,yc=z["source__outputs"],z["answer__outputs"]
    hs=z["source__state"]/d
    hc=z["answer__state"]
    e=yc-ys
    allerr.append(e)
    print(f"PASS {p}")
    print("  max absolute error:",float(np.max(np.abs(e))))
    print("  per output:",np.max(np.abs(e),axis=(0,1)).tolist())
    print("  per sequence:",np.max(np.abs(e),axis=(1,2)).tolist())
    print("  RMS:",float(np.sqrt(np.mean(e**2))))
    print("  steps exceeding 1e-4:",int(np.count_nonzero(np.any(np.abs(e)>1e-4,axis=2))))
    print("  digital-state max difference:",float(np.max(np.abs(hc[:,:,digital]-hs[:,:,digital]))))
    print("  counter-state max error:",float(np.max(np.abs(hc[:,:,6]/(2.0**-12)-hs[:,:,6]))))
    print("  first-counter carries per sequence:",hs[:,:,28].sum(axis=1).tolist())
    print("  second-counter maximum carry:",float(hs[:,:,27].max()))
e=np.concatenate(allerr,axis=0)
print("ALL: max",float(np.max(np.abs(e))),"RMS",float(np.sqrt(np.mean(e**2))))
print("Candidate SHA256:",hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())
```

> **Reviewer note on this step (code): allowed.** It analyzes saved EXECUTE results without changing the weights.

**Test harness** (ran the program)

~~~~text
PASS 1
  max absolute error: 9.129070832614161e-10
  per output: [7.959575221150317e-10, 9.129070832614161e-10, 3.032218920395735e-10, 1.2472689547848859e-10]
  per sequence: [9.129070832614161e-10, 5.314313433757434e-10, 6.01227956309458e-10, 8.846559040875945e-10, 6.29643892580134e-10, 7.959575221150317e-10, 7.926832523708072e-10, 6.475513458781279e-10]
  RMS: 1.7164808849541282e-10
  steps exceeding 1e-4: 0
  digital-state max difference: 0.0
  counter-state max error: 0.01714811856522136
  first-counter carries per sequence: [3.0, 3.0, 3.0, 3.0, 3.0, 4.0, 3.0, 3.0]
  second-counter maximum carry: 0.0
PASS 2
  max absolute error: 9.606648809779017e-10
  per output: [6.548730446809259e-10, 9.606648809779017e-10, 3.032218920395735e-10, 1.1256751086818895e-10]
  per sequence: [9.606648809779017e-10, 6.987348477593969e-10, 5.705396155519793e-10, 6.419997866657923e-10, 6.006399821956165e-10, 8.155676134435907e-10, 8.521845451525678e-10, 7.373053279025044e-10]
  RMS: 1.6876607421064175e-10
  steps exceeding 1e-4: 0
  digital-state max difference: 0.0
  counter-state max error: 0.02079369978977219
  first-counter carries per sequence: [2.0, 2.0, 2.0, 2.0, 2.0, 3.0, 3.0, 3.0]
  second-counter maximum carry: 0.0
PASS 3
  max absolute error: 9.096656761187205e-10
  per output: [8.149076968777536e-10, 9.096656761187205e-10, 3.104410062348961e-10, 1.5522072516205299e-10]
  per sequence: [8.149076968777536e-10, 8.149076968777536e-10, 6.984923750508187e-10, 6.984923750508187e-10, 9.096656761187205e-10, 9.096656761187205e-10, 9.096656761187205e-10, 9.096656761187205e-10]
  RMS: 4.096898858653956e-10
  steps exceeding 1e-4: 0
  digital-state max difference: 0.0
  counter-state max error: 0.018140514026779186
  first-counter carries per sequence: [5.0, 3.0, 0.0, 0.0, 2.0, 2.0, 2.0, 10.0]
  second-counter maximum carry: 0.0
ALL: max 9.606648809779017e-10 RMS 2.7434215660314995e-10
Candidate SHA256: 4c065fb5273d950d1b81f838645e665e40c6e6e129d84829eb4c610879c75a11

[passes left 47 of 50; replies left 80 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 11: Astra

Built the 41-unit GRU using saturated Boolean gates and scaled analogue registers.

CHECK passed. EXECUTE passes 1–3 tested 24 sequences of 256 steps: maximum error \(9.61\times10^{-10}\), with exact discrete-state agreement. This supports the analytic design; hidden grading sequences were not tested.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
