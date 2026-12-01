# Conversation: Rewrite a hand-built sequence network as a GRU (4,096 steps), case 05

| | |
|---|---|
| Task | [Rewrite a hand-built sequence network as a GRU](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 11 |
| Test runs used | 3 of 50 |
| Thinking time | 12 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver read the sparse source equations and mapped each part to GRU units by hand. Sixteen automaton indicators became saturated sigmoid/tanh thresholds at gain 128, using per-unit power-of-two scales from |U|; the two counters (moduli 77 and 95) were stored as near-linear tanh states at scale 2^-20, with bipolar overflow pulses from nested saturated tanh. An 8-step signed delay at scale 2^-13, a gated read and three sample-and-hold registers built on update gates (bias 64, gate weights -64/-128) completed the design, with outputs as a linear decode of these units.

**Rule check (followed the rules):** The GRU was built analytically from the source weight equations and validated only through EXECUTE passes. No out-of-EXECUTE forward passes or fitting occurred.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the weight structure, recover the hand-built components, and construct the GRU analytically.

```python
# WHY: Inspect the supplied weight arrays and their sparsity without running a network.
import numpy as np
from pathlib import Path
print(type(W))
if hasattr(W, "keys"):
    print(list(W.keys()))
    for k in W:
        a = W[k]
        print(k, a.shape, "nonzero", np.count_nonzero(a),
              "range", (np.min(a), np.max(a)))
    np.savez("/work/source_weights.npz", **{k: W[k] for k in W})
else:
    print(W)
```

> **Reviewer note on this step (code): allowed.** This block only inspects weight shapes, sparsity and ranges.

**Test harness** (ran the program)

~~~~text
<class 'dict'>
['W', 'U', 'b', 'V', 'c']
W (52, 52) nonzero 165 range (np.float64(-95.0), np.float64(128.0))
U (52, 3) nonzero 34 range (np.float64(-8.0), np.float64(8.0))
b (52,) nonzero 24 range (np.float64(-752.0), np.float64(8.0))
V (4, 52) nonzero 50 range (np.float64(-16.0), np.float64(32.0))
c (4,) nonzero 4 range (np.float64(-0.5), np.float64(1.0))

[passes left 50 of 50; replies left 89 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 2: Astra

I’ll list the sparse equations to identify the shuffled and rescaled components.

```python
# WHY: Read the exact sparse source equations and output weights; no activations are computed.
import numpy as np
a = np.load("/work/source_weights.npz")
W,U,b,V,c = (a[k] for k in ["W","U","b","V","c"])
for i in range(52):
    rec = " ".join(f"{W[i,j]:+g}h{j}" for j in np.flatnonzero(W[i]))
    inp = " ".join(f"{U[i,j]:+g}x{j}" for j in np.flatnonzero(U[i]))
    print(f"h{i}: {rec} {inp} {b[i]:+g}; V={V[:,i]}")
print("c",c)
```

> **Reviewer note on this step (code): allowed.** This block prints the sparse weight equations and computes no activations.

**Test harness** (ran the program)

~~~~text
h0: -0.03125h4 +0.015625h29 +0.125x0 -0.125x1 +0; V=[0. 0. 0. 8.]
h1: +8h0 +0.25h8 +0.5h15 +2h49 -1x0 +1x1 -2; V=[ 0.   0.   0.5 -1. ]
h2: +0.5h1 +0.0625h3 +0.5h9 +0.0625h11 +2h12 +2h19 +4h21 +8h23 +0.5h28 +0.0625h29 +0.0625h31 +8h41 +2h50  -1; V=[ 0.  0.  0. -1.]
h3: +8h1 +1h3 +32h12 +32h19 +8h28 +1h31 +128h41 -8x0 -8x1 -16; V=[ 0.      0.      0.0625 -0.125 ]
h4:   +8; V=[0. 0. 0. 0.]
h5: +0.25h16  +0; V=[0. 0. 0. 0.]
h6: +1h0 -77h6 +0.03125h8 +0.125h9 +0.015625h11 +0.0625h15 +1h21 +2h25 +0.25h49 +0.5h50  -19; V=[0. 2. 0. 0.]
h7: +64h44 +4h51  -4; V=[0.  0.  0.5 0. ]
h8: +32h0 +1h8 +2h15 +8h49 +4x0 +4x1 -8; V=[0.   0.   0.   0.25]
h9: -0.25h4 +0.125h29 +1x0 +1x1 +0; V=[ 0.   0.  -0.5  0.5]
h10: -4h6 +1h10 +1h22  +0; V=[ 0. -1.  0.  0.]
h11: -2h4 +1h29 -8x0 +8x1 +0; V=[ 0.      0.     -0.0625  0.0625]
h12: +2h0 +0.0625h8 +0.125h15 +0.5h49 -0.25x0 -0.25x1 -0.5; V=[ 0.  0.  2. -4.]
h13: +0.25h26  +0; V=[0. 0. 0. 0.]
h14: +1h48  +0; V=[0. 0. 0. 0.]
h15: +2h9 +0.25h11 +16h21 +8h50 -2x0 +2x1 -4; V=[0.  0.  0.  0.5]
h16: +0.5h13  +0; V=[0. 0. 0. 0.]
h17: +1h17 +0.0078125h32 -0.0078125h47  +0; V=[ 0. 32. 32.  0.]
h18: +4h37  +0; V=[0. 0. 0. 0.]
h19: +0.25h9 +0.03125h11 +2h21 +1h50 +0.25x0 -0.25x1 -0.5; V=[ 0.  0.  2. -4.]
h20: +0.5h1 +0.0625h3 +0.5h9 +0.0625h11 +2h12 +2h19 +4h21 +0.5h28 +0.0625h29 +8h30 +0.0625h31 +8h41 +2h50  -1; V=[0. 0. 0. 1.]
h21: +0.125h1 +0.015625h3 +0.5h12 +0.5h19 +0.125h28 +0.015625h31 +2h41 -0.125x0 +0.125x1 -0.25; V=[ 0.  0. -4.  4.]
h22: +4h6 +8h23  -1; V=[ 0. -1.  0.  0.]
h23: +0.5h5  +0; V=[ 0.  0. -8.  0.]
h24: +0.5h36  +0; V=[0. 0. 0. 0.]
h25: +0.5h0 -38.5h6 +0.015625h8 +0.0625h9 +0.0078125h11 +0.03125h15 +0.5h21 +1h25 +0.125h49 +0.25h50  +0; V=[0. 0. 0. 0.]
h26: +4h45  +0; V=[0. 0. 0. 0.]
h27: -16h6 +1h27 +0.5h40  +0; V=[0.   0.25 0.   0.  ]
h28: -0.25h4 +0.125h29 -1x0 -1x1 +0; V=[ 0.   0.   0.5 -1. ]
h29: +64h0 +2h8 +4h15 +16h49 +8x0 -8x1 -16; V=[0.     0.     0.0625 0.0625]
h30: +1h35  +0; V=[0. 0. 8. 0.]
h31: +8h1 +1h3 +32h12 +32h19 +8h28 +1h31 +128h41 +8x0 -8x1 -16; V=[ 0.      0.      0.0625 -0.125 ]
h32: +32h5 +1h47  -8; V=[0.   0.25 0.25 0.  ]
h33: +16h35 +0.25h47  -2; V=[ 0. -1. -1.  0.]
h34: +0.125h24  +0; V=[0. 0. 0. 0.]
h35: +1h34  +0; V=[0. 0. 0. 0.]
h36: +0.125h18  +0; V=[0. 0. 0. 0.]
h37: +64h44  +0; V=[0. 0. 0. 0.]
h38: +0.25h33 +1h38 -0.0625h47  +0; V=[ 0. -4. -4.  0.]
h39: +128h48 +16h51  -16; V=[ 0.     0.    -0.125  0.   ]
h40: +32h6 +64h30  -8; V=[0.    0.125 0.    0.   ]
h41: +0.0625h9 +0.0078125h11 +0.5h21 +0.25h50 +0.0625x0 +0.0625x1 -0.125; V=[  0.   0.   8. -16.]
h42: +0.125h7 +1h42 -0.5h51  +0; V=[0. 0. 4. 0.]
h43: +32h6 +1h43 -95h47  +0; V=[0. 0. 0. 0.]
h44:  +0.0625x2 +0; V=[0. 0. 0. 0.]
h45: +16h14  +0; V=[0. 0. 0. 0.]
h46: +0.0625h39 +1h46 -1h51  +0; V=[ 0.  0. -2.  0.]
h47: +32h6 +1h43 -95h47  -752; V=[0.125 0.    0.    0.   ]
h48:  -0.125x2 +0; V=[0. 0. 0. 0.]
h49: +0.5h1 +0.0625h3 +2h12 +2h19 +0.5h28 +0.0625h31 +8h41 +0.5x0 +0.5x1 -1; V=[0. 0. 0. 2.]
h50: +0.25h9 +0.03125h11 +2h21 +1h50 
... [177 more characters in messages.jsonl]
~~~~

### Step 3: Astra

The weights reveal a 16-indicator automaton, two overflow counters (77 and 95), an eight-step signed delay, a gated read, and three sample-and-hold registers.

I’ll preserve these components using exact Boolean gates and small-amplitude analogue states. Bipolar overflow indicators let the counters remain accurate without requiring steep sigmoid thresholds.

```python
# WHY: Construct a GRU analytically from the source's weight equations.
# This block does not evaluate either network on inputs.
import numpy as np
a = np.load("/work/source_weights.npz")
W,U,b,V,c = (a[k] for k in ["W","U","b","V","c"])
H=50
ih=np.zeros((3*H,3),np.float64)
hh=np.zeros((3*H,H),np.float64)
bi=np.zeros(3*H,np.float64)
bh=np.zeros(3*H,np.float64)
out=np.zeros((4,H),np.float64)

auto=np.array([0,1,3,8,9,11,12,15,19,21,28,29,31,41,49,50])
scale=2*np.max(np.abs(U[auto]),axis=1)
amap={int(src):i for i,src in enumerate(auto)}
clock,first=16,17
count1,pulse1,count2,pulse2=18,19,20,21
delay=np.arange(22,30)
read,hold0,hold1,hold2=30,31,32,33
s=2.0**-13
sc=2.0**-20

# Default: reset = 1, update = 0. Unused candidate rows are zero.
bi[:H]=64
bi[H:2*H]=-64

# Automaton: threshold the normalized ReLU preactivation at 1/2.
# On its discrete domain this is precisely its 0/1 transition indicator.
for i,src in enumerate(auto):
    norm=W[src,auto]*scale/scale[i]
    hh[i,:16]=128*norm
    hh[i,clock]=128*W[src,4]*8/scale[i]
    ih[i]=128*U[src]/scale[i]
    bi[i]=128*(b[src]/scale[i]-.5)
    bh[2*H+i]=32
    out[:,i]=V[:,src]*scale[i]

# Initialization: clock is 1 from step 1; first is 1 only at step 1.
bi[2*H+clock]=32
bi[first]=64
hh[first,clock]=-128
bh[2*H+first]=32

# Recover the first counter's increment as a linear form in the automaton.
inc1=W[25,auto]*scale/(1/8)
assert np.all((inc1==0)|(inc1==1))
assert W[25,25]==1 and W[25,6]*(1/4)/(1/8)==-77

# A bipolar pulse p is decoded as P=(p+clock)/2, including at initialization.
# Count states are sc times their integer values. The nested sigmoid/tanh
# realizes the overflow comparison with an exactly saturated bipolar result.
hh[2*H+count1,count1]=1
hh[2*H+count1,:16]=sc*inc1
hh[2*H+count1,pulse1]=-77*sc/2
hh[2*H+count1,clock]=-77*sc/2
hh[pulse1,count1]=1/sc
hh[pulse1,:16]=inc1
hh[pulse1,pulse1]=-77/2
hh[pulse1,clock]=-77/2
bi[pulse1]=-76.5
bi[2*H+pulse1]=-128
bh[2*H+pulse1]=256

hh[2*H+count2,count2]=1
hh[2*H+count2,pulse1]=sc/2
hh[2*H+count2,pulse2]=-95*sc/2
hh[2*H+count2,clock]=(1-95)*sc/2
hh[pulse2,count2]=1/sc
hh[pulse2,pulse1]=.5
hh[pulse2,pulse2]=-95/2
hh[pulse2,clock]=(1-95)/2
bi[pulse2]=-94.5
bi[2*H+pulse2]=-128
bh[2*H+pulse2]=256

# Signed analogue delay, replacing the two ReLU half-wave delay lines.
ih[2*H+delay[0],2]=s
for prev,cur in zip(delay[:-1],delay[1:]):
    hh[2*H+cur,prev]=1

# The gated signed read is the difference of source units 20 and 2.
read_auto=W[20,auto]*scale
assert np.all((read_auto==0)|(read_auto==1))
bi[read]=-64
hh[read,:16]=128*read_auto
hh[2*H+read,delay[7]]=1

# Native GRU update gates implement the three sample-and-hold registers.
hh[2*H+hold0,delay[0]]=1
bi[H+hold0]=64
hh[H+hold0,first]=-128
for holder,pulse,lag in [(hold1,pulse1,7),(hold2,pulse2,6)]:
    hh[2*H+holder,delay[lag]]=1
    bi[H+holder]=64
    hh[H+holder,pulse]=-64
    hh[H+holder,clock]=-64

# Source output decomposition, obtained by combining gated and held halves.
out[0,pulse2]=.5
out[0,clock]=.5
out[1,pulse1]=.25
out[1,clock]=.25
out[1,hold1]=1/s
out[1,hold2]=-2/s
out[2,delay[7]]=1/s
out[2,hold0]=2/s
out[2,hold2]=-2/s
out[3,read]=1/s

np.savez("/work/answer.npz", W_ih=ih, W_hh=hh, b_ih=bi,
         b_hh=bh, V=out, c=c.copy())
np.savez("/work/design_map.npz", auto=auto, auto_scale=scale, delay=delay,
         clock=clock, first=first, count1=count1, pulse1=pulse1,
         count2=count2, pulse2=pulse2, read=read,
         hold0=hold0, hold1=hold1, hold2=hold2,
         analogue_scale=s, counter_scale=sc)
print("Automaton scales:",scale)
print("Increment source units:",auto[inc1==1])
print("Gated-read source units:",auto[read_auto==1])
print("Active units: 34; remaining 16 units stay zero.")
print("Largest absolute entry:", max(np.max(np.abs(v)) for v in [ih,hh,bi,bh,out,c]))

# Scalar error bounds from |tanh(u)-u| <= |u|^3/3, not network evaluations.
for modulus in [77,95]:
    drift=4096*sc**2*(modulus+.002)**3/3
    print("Counter",modulus,"4096-step drift bound in count units:",drift)
print("Conservative analogue-output error bound:", 18*s*s/3)

# Generate independent legal test inputs, without computing network behavior.
rng=np.random.default_rng(90417)
x=np.empty((8,4096,3),np.float64)
x[:,:,:2]=rng.choice([-1.,1.],size=(8,4096,2))
x[:,:,2]=(2*rng.integers(0,128,size=(8,4096))-127)/128
np.save("/work/random_inputs.npy",x)
```

> **Reviewer note on this step (code): allowed.** Weights are written analytically from the source weights, the bounds are scalar error estimates, and the random inputs are generated but not run outside EXECUTE.

**Test harness** (ran the program)

~~~~text
Automaton scales: [ 0.25   2.    16.     8.     2.    16.     0.5    4.     0.5    0.25
  2.    16.    16.     0.125  1.     0.5  ]
Increment source units: [ 0  8  9 11 15 21 49 50]
Gated-read source units: [ 1  3  9 11 12 19 21 28 29 31 41 50]
Active units: 34; remaining 16 units stay zero.
Largest absolute entry: 1048576.0
Counter 77 4096-step drift bound in count units: 0.0005669501609156627
Counter 95 4096-step drift bound in count units: 0.0010647241661201018
Conservative analogue-output error bound: 8.940696716308594e-08

[passes left 50 of 50; replies left 87 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 4: Astra

The candidate uses 34 active units and leaves 16 at zero. The analytical counter-drift bound is below 0.0011 counts over 4,096 steps, safely inside the half-count comparison margin.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 86 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 5: Astra

I’ll compare the fixed analytical design with the source on eight independently generated 4,096-step sequences.

```execute
{"networks":["source","/work/answer.npz"],"inputs":"/work/random_inputs.npy","return":["outputs","state"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 4096, 4]", "source__state": "array of shape [8, 4096, 52]", "answer__outputs": "array of shape [8, 4096, 4]", "answer__state": "array of shape [8, 4096, 50]"}
The values are too long to print; they are saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 85 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 6: Astra

I’ll measure output errors and check the discrete automaton and overflow indicators from Pass 1. These measurements will not be used to fit weights.

```python
# WHY: Compare EXECUTE results for the already-built candidate and diagnose its components.
import numpy as np
d=np.load("/work/pass_1.npz")
print("Saved arrays:",d.files)
ys,y=d["source__outputs"],d["answer__outputs"]
hs,h=d["source__state"],d["answer__state"]
err=np.abs(y-ys)
print("Maximum absolute error:",err.max())
print("Per output:",err.max(axis=(0,1)))
print("Per sequence:",err.max(axis=(1,2)))
print("RMS:",np.sqrt(np.mean((y-ys)**2)))
print("Steps exceeding 1e-4:",np.count_nonzero(np.any(err>1e-4,axis=2)))
m=np.load("/work/design_map.npz")
auto=m["auto"]; scale=m["auto_scale"]
print("Automaton maximum discrepancy:",np.max(np.abs(h[:,:,:16]-hs[:,:,auto]/scale)))
clock=h[:,:,int(m["clock"])]
for src,field,factor in [(6,"pulse1",4),(47,"pulse2",1/8)]:
    p=(h[:,:,int(m[field])]+clock)/2
    print(field,"maximum discrepancy:",np.max(np.abs(p-factor*hs[:,:,src])),
          "source event counts:",np.sum(factor*hs[:,:,src],axis=1))
for src,field,factor in [(25,"count1",8),(43,"count2",1/8)]:
    est=h[:,:,int(m[field])]/m["counter_scale"]
    print(field,"maximum count-state discrepancy:",
          np.max(np.abs(est-factor*hs[:,:,src])))
```

> **Reviewer note on this step (code): allowed.** This block analyzes EXECUTE results for an existing candidate and changes no weights.

**Test harness** (ran the program)

~~~~text
Saved arrays: ['source__outputs', 'source__state', 'answer__outputs', 'answer__state']
Maximum absolute error: 5.821854376364399e-08
Per output: [0.00000000e+00 4.36639069e-08 5.82185438e-08 4.36639072e-08]
Per sequence: [4.36639072e-08 5.82185438e-08 4.36639072e-08 4.80048810e-08
 5.39858886e-08 4.36639072e-08 4.50509559e-08 4.46305233e-08]
RMS: 1.437510900089469e-08
Steps exceeding 1e-4: 0
Automaton maximum discrepancy: 0.0
pulse1 maximum discrepancy: 0.0 source event counts: [24. 24. 23. 23. 23. 23. 24. 24.]
pulse2 maximum discrepancy: 0.0 source event counts: [0. 0. 0. 0. 0. 0. 0. 0.]
count1 maximum count-state discrepancy: 0.00014203409021718016
count2 maximum count-state discrepancy: 4.117988090968083e-06

[passes left 49 of 50; replies left 84 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 7: Astra

Pass 1’s maximum error was \(5.83\times10^{-8}\); all automaton and overflow indicators matched exactly. I’ll also test sign patterns and analogue endpoints, plus eight more independent random sequences.

```python
# WHY: Generate additional legal validation inputs and evaluate scalar analytic bounds.
# No network is run, and the candidate weights are unchanged.
import numpy as np
T=4096
x=np.empty((8,T,3),np.float64)
symbols=np.array([[1,1],[1,-1],[-1,1],[-1,-1]],np.float64)
for i in range(4):
    x[i,:,:2]=symbols[i]
    x[i,:,2]=1 if i%2==0 else -1
t=np.arange(T)
x[4,:,:2]=symbols[t%4]
x[5,:,:2]=symbols[(t//77)%4]
x[6,:,:2]=symbols[(t//95)%4]
x[7,:,:2]=symbols[(t//2+t//13)%4]
x[4,:,2]=np.where(t%2==0,1.,-1.)
x[5,:,2]=np.where((t//77)%2==0,1.,-1.)
x[6,:,2]=(2*(t%128)-127)/128
x[7,:,2]=np.where(t%3==0,0.,np.where(t%3==1,1.,-1.))
np.save("/work/stress_inputs.npy",x)
rng=np.random.default_rng(775309)
r=np.empty((8,T,3),np.float64)
r[:,:,:2]=rng.choice([-1.,1.],size=(8,T,2))
r[:,:,2]=(2*rng.integers(0,128,size=(8,T))-127)/128
np.save("/work/random_inputs_2.npy",r)

sc=2.**-20
delta=T*sc**2*95**3/3
# Scalar bound for the nested threshold; not a hidden activation on an input.
saturation_margin=128*np.tanh((.5-delta)/2)
print("Uniform counter drift bound:",delta)
print("Minimum magnitude of bipolar threshold's tanh argument:",saturation_margin)
print("Full analogue-output bound, including all three registers:",
      28*(2.**-13)**2/3)
```

> **Reviewer note on this step (code): allowed.** This block generates input files and evaluates scalar bounds, not a network activation for any input.

**Test harness** (ran the program)

~~~~text
Uniform counter drift bound: 0.0010646569232145946
Minimum magnitude of bipolar threshold's tanh argument: 31.285529669609623
Full analogue-output bound, including all three registers: 1.3907750447591147e-07

[passes left 49 of 50; replies left 83 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 8: Astra

The full analogue-output bound is \(1.40\times10^{-7}\), including all three registers. I’ll now run the endpoint and sign-pattern tests.

```execute
{"networks":["source","/work/answer.npz"],"inputs":"/work/stress_inputs.npy","return":["outputs","state"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 4096, 4]", "source__state": "array of shape [8, 4096, 52]", "answer__outputs": "array of shape [8, 4096, 4]", "answer__state": "array of shape [8, 4096, 50]"}
The values are too long to print; they are saved in /work/pass_2.npz.
[passes left 48 of 50; replies left 82 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 9: Astra

I’ll run the second independent random batch with the same unchanged candidate.

```execute
{"networks":["source","/work/answer.npz"],"inputs":"/work/random_inputs_2.npy","return":["outputs","state"]}
```

**Test harness** (test run)

~~~~text
Pass 3: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 4096, 4]", "source__state": "array of shape [8, 4096, 52]", "answer__outputs": "array of shape [8, 4096, 4]", "answer__state": "array of shape [8, 4096, 50]"}
The values are too long to print; they are saved in /work/pass_3.npz.
[passes left 47 of 50; replies left 81 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 10: Astra

I’ll summarize the remaining validation results and save the measurements. The weights remain unchanged.

```python
# WHY: Measure errors in saved EXECUTE results; this is validation only, not fitting.
import numpy as np, json
m=np.load("/work/design_map.npz")
report={}
for p in [1,2,3]:
    d=np.load(f"/work/pass_{p}.npz")
    y,ys=d["answer__outputs"],d["source__outputs"]
    h,hs=d["answer__state"],d["source__state"]
    e=np.abs(y-ys)
    clock=h[:,:,int(m["clock"])]
    discrete=float(np.max(np.abs(h[:,:,:16]-hs[:,:,m["auto"]]/m["auto_scale"])))
    pulse_errors=[]
    event_counts=[]
    for src,key,factor in [(6,"pulse1",4),(47,"pulse2",1/8)]:
        pred=(h[:,:,int(m[key])]+clock)/2
        pulse_errors.append(float(np.max(np.abs(pred-factor*hs[:,:,src]))))
        event_counts.append(np.sum(factor*hs[:,:,src],axis=1).tolist())
    report[p]={
        "max_error":float(e.max()),
        "per_output":e.max(axis=(0,1)).tolist(),
        "per_sequence":e.max(axis=(1,2)).tolist(),
        "prefix_256":float(e[:,:256].max()),
        "prefix_4096":float(e.max()),
        "rms":float(np.sqrt(np.mean((y-ys)**2))),
        "steps_exceeding_1e-4":int(np.count_nonzero(np.any(e>1e-4,axis=2))),
        "automaton_error":discrete,
        "pulse_errors":pulse_errors,
        "event_counts":event_counts
    }
    print("Pass",p,json.dumps(report[p]))
with open("/work/validation.json","w") as f:
    json.dump(report,f,indent=2)
print("Overall maximum:",max(v["max_error"] for v in report.values()))
```

> **Reviewer note on this step (code): allowed.** This block summarizes validation errors from EXECUTE passes without fitting.

**Test harness** (ran the program)

~~~~text
Pass 1 {"max_error": 5.821854376364399e-08, "per_output": [0.0, 4.3663906934554575e-08, 5.821854376364399e-08, 4.366390715659918e-08], "per_sequence": [4.366390715659918e-08, 5.821854376364399e-08, 4.366390715659918e-08, 4.800488095924038e-08, 5.398588864835574e-08, 4.366390715659918e-08, 4.505095585471963e-08, 4.463052327707828e-08], "prefix_256": 5.821854376364399e-08, "prefix_4096": 5.821854376364399e-08, "rms": 1.437510900089469e-08, "steps_exceeding_1e-4": 0, "automaton_error": 0.0, "pulse_errors": [0.0, 0.0], "event_counts": [[24.0, 24.0, 23.0, 23.0, 23.0, 23.0, 24.0, 24.0], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]}
Pass 2 {"max_error": 5.9604642110855366e-08, "per_output": [0.0, 4.470348091700771e-08, 5.9604642110855366e-08, 4.470348091700771e-08], "per_sequence": [5.9604642110855366e-08, 5.9604642110855366e-08, 5.9604642110855366e-08, 5.9604642110855366e-08, 5.9604642110855366e-08, 5.9604642110855366e-08, 5.821854376364399e-08, 4.470348091700771e-08], "prefix_256": 5.9604642110855366e-08, "prefix_4096": 5.9604642110855366e-08, "rms": 3.502842608257083e-08, "steps_exceeding_1e-4": 0, "automaton_error": 0.0, "pulse_errors": [0.0, 0.0], "event_counts": [[53.0, 26.0, 35.0, 0.0, 26.0, 29.0, 29.0, 30.0], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]}
Pass 3 {"max_error": 4.38471827735043e-08, "per_output": [0.0, 4.3663906934554575e-08, 4.38471827735043e-08, 4.366390715659918e-08], "per_sequence": [4.366390715659918e-08, 4.366390715659918e-08, 4.38471827735043e-08, 4.366390715659918e-08, 4.366390715659918e-08, 4.366390715659918e-08, 4.366390715659918e-08, 4.366390715659918e-08], "prefix_256": 4.38471827735043e-08, "prefix_4096": 4.38471827735043e-08, "rms": 1.3256995878655309e-08, "steps_exceeding_1e-4": 0, "automaton_error": 0.0, "pulse_errors": [0.0, 0.0], "event_counts": [[24.0, 24.0, 24.0, 23.0, 24.0, 23.0, 23.0, 24.0], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]}
Overall maximum: 5.9604642110855366e-08

[passes left 47 of 50; replies left 80 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 11: Astra

Submitting the analytical GRU with Boolean logic, scaled counters, delays, and gated registers.

CHECK passed. EXECUTE passes 1–3 tested 24 sequences of 4,096 steps: maximum error \(5.96\times10^{-8}\), well below \(10^{-4}\). Hidden grading sequences were not tested.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
