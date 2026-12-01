# Conversation: Rewrite a hand-built sequence network as a GRU (4,096 steps), case 10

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

**What Astra did:** The solver undid the power-of-two rescaling to normalize the weights, then read off the 16-unit automaton, the period-25 first counter, the period-243 second counter, the delay line and the hold registers. It built the GRU by hand from these equations: automaton units as saturated threshold units (gain 128), an 8-stage small-amplitude (2^-19) tanh delay line, a small-amplitude (2^-14) integrator counter with a thresholded pulse, and the sample-and-hold registers and gated read-out written directly with update gates (bias ±64, which gives z exactly 1 or 0). It dropped the second counter and its register, arguing they stay zero because 4096//25 = 163 < 243, checked the output map as an exact weight identity, and wrote analytic error bounds.

**Rule check (followed the rules):** The solver recovered the circuit from the weights, built the GRU analytically, and tested it only through EXECUTE. No out-of-EXECUTE execution and no fitting occurred.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the weights to recover the hand-built circuit, then construct the GRU analytically without fitting to outputs.

```python
# WHY: Inspect the supplied weight arrays and available file layout; no network is run.
import numpy as np, os
print(type(W))
if isinstance(W, dict):
    print({k: (v.shape, v.dtype) for k,v in W.items()})
else:
    print(getattr(W, "shape", None))
print(os.listdir('/work'))
```

> **Reviewer note on this step (code): allowed.** Only inspects array shapes and the file listing.

**Test harness** (ran the program)

~~~~text
<class 'dict'>
{'W': ((52, 52), dtype('float64')), 'U': ((52, 3), dtype('float64')), 'b': ((52,), dtype('float64')), 'V': ((4, 52), dtype('float64')), 'c': ((4,), dtype('float64'))}
['_public.npz', '_block.py']

[passes left 50 of 50; replies left 89 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 2: Astra

I’ll list the sparse equations and output coefficients to identify the automaton, counters, and analogue storage.

```python
# WHY: Read sparse weight equations to recover the source circuit and its power-of-two scales.
import numpy as np
for i in range(52):
    print(f'{i:2} b={W["b"][i]:g} U={W["U"][i]}  W='+
          ' '.join(f'{j}:{W["W"][i,j]:g}' for j in np.flatnonzero(W["W"][i]))+
          '  V='+str(W["V"][:,i]))
print("c", W["c"])
```

> **Reviewer note on this step (code): allowed.** Prints weight entries; no network is run.

**Test harness** (ran the program)

~~~~text
 0 b=0 U=[0. 0. 0.]  W=0:1 38:4 41:-64  V=[ 0.    0.   -0.25  0.  ]
 1 b=-0.0625 U=[0. 0. 0.]  W=8:0.125 41:1  V=[ 0.  0. 16.  0.]
 2 b=0 U=[0. 0. 0.]  W=5:4  V=[0. 0. 0. 0.]
 3 b=-0.5 U=[0.25 0.25 0.  ]  W=3:1 12:1 39:8 44:0.25 51:0.25  V=[0. 0. 0. 0.]
 4 b=-2 U=[0. 0. 0.]  W=3:4 9:0.25 10:2 12:4 16:8 17:0.25 28:1 29:8 35:0.5 36:32 39:32 40:2 44:1 51:1  V=[0. 0. 1. 0.]
 5 b=0 U=[0.  0.  0.5]  W=  V=[0. 0. 0. 0.]
 6 b=0 U=[0. 0. 0.]  W=2:0.03125  V=[0. 0. 0. 0.]
 7 b=-242 U=[0. 0. 0.]  W=7:-243 30:0.25 41:16  V=[ 0. -1.  0.  0.]
 8 b=0 U=[0. 0. 0.]  W=31:0.03125  V=[0. 2. 0. 0.]
 9 b=-8 U=[4. 4. 0.]  W=26:16 45:32 49:16  V=[ 0.    0.   -0.25  0.  ]
10 b=0 U=[0.5 0.5 0. ]  W=9:0.125 10:1 17:0.125 35:0.25 37:-0.0625 40:1  V=[ 0.  0. -2.  0.]
11 b=0 U=[0. 0. 0.]  W=34:0.125  V=[0. 0. 0. 0.]
12 b=-0.5 U=[-0.25 -0.25  0.  ]  W=3:1 12:1 39:8 44:0.25 51:0.25  V=[0. 0. 0. 0.]
13 b=-2 U=[0. 0. 0.]  W=7:2 34:0.125  V=[1.   0.25 0.   0.  ]
14 b=0 U=[0. 0. 0.]  W=27:0.0078125  V=[0. 0. 0. 0.]
15 b=1 U=[0. 0. 0.]  W=37:-0.0625  V=[0. 0. 0. 0.]
16 b=-0.25 U=[ 0.125 -0.125  0.   ]  W=16:1 29:1 36:4  V=[0. 0. 8. 0.]
17 b=-8 U=[-4. -4.  0.]  W=16:32 29:32 36:128  V=[ 0.    0.   -0.25  0.  ]
18 b=0 U=[0. 0. 0.]  W=7:-1 13:0.5 18:1  V=[2.  0.5 0.  0. ]
19 b=0 U=[0. 0. 0.]  W=24:0.25  V=[0. 0. 0. 0.]
20 b=0 U=[ 0.    0.   -0.25]  W=  V=[0. 0. 0. 0.]
21 b=0 U=[0. 0. 0.]  W=15:-1 21:1 47:0.125  V=[ 0.   0.5 -1.5  0.5]
22 b=-2 U=[0. 0. 0.]  W=3:4 8:4 9:0.25 10:2 12:4 16:8 17:0.25 29:8 35:0.5 36:32 39:32 40:2 44:1 51:1  V=[ 0.  0. -1.  0.]
23 b=0 U=[0. 0. 0.]  W=6:2  V=[0. 0. 0. 0.]
24 b=0 U=[0. 0. 0.]  W=11:0.5  V=[0. 0. 0. 0.]
25 b=0 U=[0. 0. 0.]  W=23:1  V=[0. 0. 0. 0.]
26 b=-0.5 U=[ 0.25 -0.25  0.  ]  W=3:1 12:1 39:8 44:0.25 51:0.25  V=[0. 0. 2. 0.]
27 b=0 U=[0. 0. 0.]  W=19:32  V=[0. 0. 0. 0.]
28 b=0 U=[0. 0. 0.]  W=14:32  V=[ 0.  -0.5  0.   0. ]
29 b=0 U=[-0.125  0.125  0.   ]  W=9:0.03125 10:0.25 17:0.03125 35:0.0625 37:-0.015625 40:0.25  V=[0. 0. 8. 0.]
30 b=0 U=[0. 0. 0.]  W=7:-972 30:1 41:64  V=[0. 0. 0. 0.]
31 b=0 U=[0. 0. 0.]  W=32:32  V=[0. 0. 0. 0.]
32 b=0 U=[0. 0. 0.]  W=25:4  V=[0. 0. 0. 0.]
33 b=-2 U=[0. 0. 0.]  W=5:4 15:2  V=[ 0.   -0.25  0.75 -0.25]
34 b=0 U=[0. 0. 0.]  W=20:64  V=[0. 0. 0. 0.]
35 b=-4 U=[2. 2. 0.]  W=16:16 29:16 36:64  V=[ 0.   0.  -0.5  0. ]
36 b=-0.0625 U=[ 0.03125 -0.03125  0.     ]  W=26:0.125 45:0.25 49:0.125  V=[ 0.  0. 32.  0.]
37 b=16 U=[0. 0. 0.]  W=  V=[0. 0. 0. 0.]
38 b=-1 U=[0. 0. 0.]  W=28:0.5 41:16  V=[ 0.  0. -1.  0.]
39 b=-0.0625 U=[-0.03125  0.03125  0.     ]  W=3:0.125 12:0.125 39:1 44:0.03125 51:0.03125  V=[0. 0. 0. 0.]
40 b=0 U=[-0.5 -0.5  0. ]  W=9:0.125 10:1 17:0.125 35:0.25 37:-0.0625 40:1  V=[ 0.  0. -2.  0.]
41 b=-1.5 U=[0. 0. 0.]  W=9:0.0078125 10:0.0625 17:0.0078125 35:0.015625 40:0.0625 41:-25 46:0.0625  V=[ 32. -16.   0.  -8.]
42 b=0 U=[0. 0. 0.]  W=1:256 41:-256 42:1  V=[0.     0.     0.0625 0.    ]
43 b=0 U=[0. 0. 0.]  W=7:-8 43:1 50:2  V=[-0.25   -0.0625  0.      0.    ]
44 b=0 U=[ 1. -1.  0.]  W=9:0.2
... [647 more characters in messages.jsonl]
~~~~

### Step 3: Astra

The weights reveal a four-state automaton and cascaded counters with periods 25 and 243. The second counter cannot fire within 4,096 steps, so its read-out stays zero. I’ll verify the rescaling and derive the signed delay and sample-and-hold equations.

```python
# WHY: Normalize the source's power-of-two rescaling and inspect the resulting circuit equations.
import numpy as np
s=np.ones(52)
vals={
0:4,1:1/16,2:2,3:1/2,4:2,5:1/2,6:1/16,7:1,8:1/2,9:8,
10:1,11:2,12:1/2,13:2,14:1/16,15:1,16:1/4,17:8,18:1,19:1/4,
20:1/4,21:1,22:2,23:1/8,24:1,25:1/8,26:1/2,27:8,28:2,29:1/4,
30:4,31:16,32:1/2,33:2,34:16,35:4,36:1/16,37:16,38:1,39:1/16,
40:1,41:1/16,42:16,43:8,44:2,45:1/4,46:1,47:8,48:1,49:1/2,50:4,51:2}
for i,v in vals.items(): s[i]=v
A=W["W"]*s[None,:]/s[:,None]; B=W["U"]/s[:,None]
d=W["b"]/s; O=W["V"]*s[None,:]
for i in range(52):
    print(f'{i:2}: b={d[i]:g} U={B[i]} W='+
          ' '.join(f'{j}:{A[i,j]:g}' for j in np.flatnonzero(A[i]))+
          ' V='+str(O[:,i]))
np.savez('/work/normalized.npz', W=A,U=B,b=d,V=O,c=W["c"],scales=s)
```

> **Reviewer note on this step (code): allowed.** Undoes the power-of-two rescaling using weights only; no input is evaluated.

**Test harness** (ran the program)

~~~~text
 0: b=0 U=[0. 0. 0.] W=0:1 38:1 41:-1 V=[ 0.  0. -1.  0.]
 1: b=-1 U=[0. 0. 0.] W=8:1 41:1 V=[0. 0. 1. 0.]
 2: b=0 U=[0. 0. 0.] W=5:1 V=[0. 0. 0. 0.]
 3: b=-1 U=[0.5 0.5 0. ] W=3:1 12:1 39:1 44:1 51:1 V=[0. 0. 0. 0.]
 4: b=-1 U=[0. 0. 0.] W=3:1 9:1 10:1 12:1 16:1 17:1 28:1 29:1 35:1 36:1 39:1 40:1 44:1 51:1 V=[0. 0. 2. 0.]
 5: b=0 U=[0. 0. 1.] W= V=[0. 0. 0. 0.]
 6: b=0 U=[0. 0. 0.] W=2:1 V=[0. 0. 0. 0.]
 7: b=-242 U=[0. 0. 0.] W=7:-243 30:1 41:1 V=[ 0. -1.  0.  0.]
 8: b=0 U=[0. 0. 0.] W=31:1 V=[0. 1. 0. 0.]
 9: b=-1 U=[0.5 0.5 0. ] W=26:1 45:1 49:1 V=[ 0.  0. -2.  0.]
10: b=0 U=[0.5 0.5 0. ] W=9:1 10:1 17:1 35:1 37:-1 40:1 V=[ 0.  0. -2.  0.]
11: b=0 U=[0. 0. 0.] W=34:1 V=[0. 0. 0. 0.]
12: b=-1 U=[-0.5 -0.5  0. ] W=3:1 12:1 39:1 44:1 51:1 V=[0. 0. 0. 0.]
13: b=-1 U=[0. 0. 0.] W=7:1 34:1 V=[2.  0.5 0.  0. ]
14: b=0 U=[0. 0. 0.] W=27:1 V=[0. 0. 0. 0.]
15: b=1 U=[0. 0. 0.] W=37:-1 V=[0. 0. 0. 0.]
16: b=-1 U=[ 0.5 -0.5  0. ] W=16:1 29:1 36:1 V=[0. 0. 2. 0.]
17: b=-1 U=[-0.5 -0.5  0. ] W=16:1 29:1 36:1 V=[ 0.  0. -2.  0.]
18: b=0 U=[0. 0. 0.] W=7:-1 13:1 18:1 V=[2.  0.5 0.  0. ]
19: b=0 U=[0. 0. 0.] W=24:1 V=[0. 0. 0. 0.]
20: b=0 U=[ 0.  0. -1.] W= V=[0. 0. 0. 0.]
21: b=0 U=[0. 0. 0.] W=15:-1 21:1 47:1 V=[ 0.   0.5 -1.5  0.5]
22: b=-1 U=[0. 0. 0.] W=3:1 8:1 9:1 10:1 12:1 16:1 17:1 29:1 35:1 36:1 39:1 40:1 44:1 51:1 V=[ 0.  0. -2.  0.]
23: b=0 U=[0. 0. 0.] W=6:1 V=[0. 0. 0. 0.]
24: b=0 U=[0. 0. 0.] W=11:1 V=[0. 0. 0. 0.]
25: b=0 U=[0. 0. 0.] W=23:1 V=[0. 0. 0. 0.]
26: b=-1 U=[ 0.5 -0.5  0. ] W=3:1 12:1 39:1 44:1 51:1 V=[0. 0. 1. 0.]
27: b=0 U=[0. 0. 0.] W=19:1 V=[0. 0. 0. 0.]
28: b=0 U=[0. 0. 0.] W=14:1 V=[ 0. -1.  0.  0.]
29: b=0 U=[-0.5  0.5  0. ] W=9:1 10:1 17:1 35:1 37:-1 40:1 V=[0. 0. 2. 0.]
30: b=0 U=[0. 0. 0.] W=7:-243 30:1 41:1 V=[0. 0. 0. 0.]
31: b=0 U=[0. 0. 0.] W=32:1 V=[0. 0. 0. 0.]
32: b=0 U=[0. 0. 0.] W=25:1 V=[0. 0. 0. 0.]
33: b=-1 U=[0. 0. 0.] W=5:1 15:1 V=[ 0.  -0.5  1.5 -0.5]
34: b=0 U=[0. 0. 0.] W=20:1 V=[0. 0. 0. 0.]
35: b=-1 U=[0.5 0.5 0. ] W=16:1 29:1 36:1 V=[ 0.  0. -2.  0.]
36: b=-1 U=[ 0.5 -0.5  0. ] W=26:1 45:1 49:1 V=[0. 0. 2. 0.]
37: b=1 U=[0. 0. 0.] W= V=[0. 0. 0. 0.]
38: b=-1 U=[0. 0. 0.] W=28:1 41:1 V=[ 0.  0. -1.  0.]
39: b=-1 U=[-0.5  0.5  0. ] W=3:1 12:1 39:1 44:1 51:1 V=[0. 0. 0. 0.]
40: b=0 U=[-0.5 -0.5  0. ] W=9:1 10:1 17:1 35:1 37:-1 40:1 V=[ 0.  0. -2.  0.]
41: b=-24 U=[0. 0. 0.] W=9:1 10:1 17:1 35:1 40:1 41:-25 46:1 V=[ 2.  -1.   0.  -0.5]
42: b=0 U=[0. 0. 0.] W=1:1 41:-1 42:1 V=[0. 0. 1. 0.]
43: b=0 U=[0. 0. 0.] W=7:-1 43:1 50:1 V=[-2.  -0.5  0.   0. ]
44: b=0 U=[ 0.5 -0.5  0. ] W=9:1 10:1 17:1 35:1 37:-1 40:1 V=[0. 0. 0. 0.]
45: b=-1 U=[-0.5 -0.5  0. ] W=26:1 45:1 49:1 V=[0. 0. 1. 0.]
46: b=0 U=[0. 0. 0.] W=9:1 10:1 17:1 35:1 40:1 41:-25 46:1 V=[0. 0. 0. 0.]
47: b=-1 U=[0. 0. 0.] W=15:1 20:1 V=[ 0.   0.5 -1.5  0.5]
48: b=0 U=[0. 0. 0.] W=15:-1 33:1 48:1 V=[ 0.  -0.5  1.5 -0.5]
49: b=-1 U=[-0.5  0.5  0. ] W=26:1 45:1 49:1 V=[0. 0. 1. 0.]
50: b=-1 U=[0. 0. 0.] W=2:1 7:1 V=[-2.  -0.5  0.   0. ]
51: b=-1 U=[-0.5 
... [120 more characters in messages.jsonl]
~~~~

### Step 4: Astra

I’ll use saturated gates for the automaton, a small-amplitude counter, an eight-stage signed delay, two held samples, and a gated read-out. This needs 31 units; the other 18 will remain zero. The counter’s conservative drift bound over 4,096 steps is below 0.081, safely inside its half-count decision margin.

```python
# WHY: Construct the GRU analytically from the normalized weight equations, and check algebraic identities and error bounds.
import numpy as np, json
Q=np.load('/work/normalized.npz')
A,B,d,O=Q['W'],Q['U'],Q['b'],Q['V']
H=49
ih=np.zeros((3*H,3),np.float64)
hh=np.zeros((3*H,H),np.float64)
bi=np.zeros(3*H,np.float64)
bh=np.zeros(3*H,np.float64)
out=np.zeros((4,H),np.float64)
bi[:H]=64.0       # Default reset gate: exactly one in the stated sigmoid convention.
bi[H:2*H]=-64.0  # Default update gate: exactly zero.

fsm=[3,9,10,12,16,17,26,29,35,36,39,40,44,45,49,51]
groups={
    'A':[3,12,39,44,51],
    'B':[9,10,17,35,40],
    'C':[26,45,49],
    'D':[16,29,36],
}
mp={src:j for j,src in enumerate(fsm)}
clock,first=16,17
delay=list(range(18,26))
counter,pulse,once,hold,read=26,27,28,29,30
K=128.0
sa=2.0**-19
sc=2.0**-14

# Each FSM ReLU preactivation is integer-valued; thresholding at 1/2
# reproduces its 0/1 value. Source unit 37 is the start-up clock.
for src,j in mp.items():
    ih[j]=K*B[src]
    bi[j]=K*(d[src]-0.5)
    for k in np.flatnonzero(A[src]):
        assert k in mp or k==37
        hh[j,mp[k] if k in mp else clock]=K*A[src,k]
    bh[2*H+j]=20.0
    out[:,j]=O[:,src]

# Clock and single first-step pulse.
bi[2*H+clock]=20.0
bi[first]=K*0.5
hh[first,clock]=-K
bh[2*H+first]=20.0

# Signed analogue delay, represented at small amplitude.
ih[2*H+delay[0],2]=sa
for j,prev in zip(delay[1:],delay[:-1]):
    hh[2*H+j,prev]=1.0

# Counter: v_t ~= v_(t-1) + B_(t-1) - 25*p_(t-1).
hh[2*H+counter,counter]=1.0
for src in groups['B']:
    hh[2*H+counter,mp[src]]=sc
hh[2*H+counter,pulse]=-25.0*sc

# Pulse: threshold the same new counter value at 24.5.
kc=64.0
bi[pulse]=-24.5*kc
hh[pulse,counter]=kc/sc
for src in groups['B']:
    hh[pulse,mp[src]]=kc
hh[pulse,pulse]=-25.0*kc
bh[2*H+pulse]=20.0

# Direct signed sample-and-hold registers replace each four-ReLU circuit.
for reg,trigger,srcdelay in [(once,first,delay[0]),(hold,pulse,delay[-1])]:
    bi[H+reg]=0.5*K
    hh[H+reg,trigger]=-K
    hh[2*H+reg,srcdelay]=1.0

# Signed analogue read-out gated by the previous automaton state not being C.
bi[read]=-0.5*K
for key in ['A','B','D']:
    for src in groups[key]:
        hh[read,mp[src]]=K
hh[2*H+read,delay[-1]]=1.0

out[:,pulse]=O[:,41]
out[1,delay[-1]]=1.0/sa
out[:,once]=np.array([0.,-0.5,1.5,-0.5])/sa
out[2,hold]=1.0/sa
out[2,read]=-2.0/sa

# Verify the output decomposition as a weight identity.
expected=np.zeros_like(O)
expected[:,fsm]=O[:,fsm]
expected[:,41]=np.array([2.,-1.,0.,-0.5])
expected[1,8]=1.; expected[1,28]=-1.
for src,sgn in [(33,1),(48,1),(47,-1),(21,-1)]:
    expected[:,src]=sgn*np.array([0.,-0.5,1.5,-0.5])
for src,sgn in [(1,1),(42,1),(38,-1),(0,-1)]:
    expected[2,src]=sgn
expected[2,4]=2.; expected[2,22]=-2.
for src in [7,13,18,43,50]:
    expected[:,src]=O[:,src]  # Zero throughout this horizon.
assert np.array_equal(expected,O)

params=dict(W_ih=ih,W_hh=hh,b_ih=bi,b_hh=bh,V=out,c=Q['c'])
assert all(v.dtype==np.float64 and np.all(np.isfinite(v)) and
           np.max(np.abs(v))<=2**20 for v in params.values())
np.savez('/work/answer.npz',**params)
with open('/work/design.json','w') as f:
    json.dump(dict(fsm=fsm,groups=groups,clock=clock,first=first,delay=delay,
                   counter=counter,pulse=pulse,once=once,hold=hold,read=read,
                   analogue_scale=sa,counter_scale=sc),f,indent=2)

# Bounds use the entire input domain, not executions at chosen inputs.
T=4096
false_pulse_bound=20*np.exp(-32)
counter_bound=T*(sc**2*(25.1**3)/3+25*false_pulse_bound)
analog_roundoff_bound=(8+1)*sa**2/3
print("max absolute parameter:",max(np.max(np.abs(v)) for v in params.values()))
print("counter drift bound:",counter_bound)
print("true-pulse reset argument lower bound:",kc*(0.5-counter_bound))
print("false pulse bound:",false_pulse_bound)
print("analogue path tanh-error bound:",analog_roundoff_bound)
print("second counter upper bound:",T//25)
print("saved /work/answer.npz; 31 active units, 18 unused units")
```

> **Reviewer note on this step (code): allowed.** Analytic GRU construction from the recovered circuit with weight identities and analytic error bounds; no forward pass and no fitting.

**Test harness** (ran the program)

~~~~text
max absolute parameter: 1048576.0
counter drift bound: 0.08043037973666678
true-pulse reset argument lower bound: 26.852455696853326
false pulse bound: 2.532833109818835e-13
analogue path tanh-error bound: 1.0913936421275139e-11
second counter upper bound: 163
saved /work/answer.npz; 31 active units, 18 unused units

[passes left 50 of 50; replies left 86 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 5: Astra

The candidate is written. Its output decomposition matches the source weights algebraically, and all parameters satisfy the magnitude limit. I’ll check the file format before testing it.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 85 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 6: Astra

I’ll generate 16 sequences from the stated input law and eight boundary/stress sequences. These will only test the already-constructed candidate.

```python
# WHY: Generate independent test inputs without evaluating either network or changing weights.
import numpy as np
rng=np.random.default_rng(20260615)
x=np.empty((16,4096,3),np.float64)
x[:,:,:2]=2*rng.integers(0,2,(16,4096,2))-1
x[:,:,2]=(2*rng.integers(0,128,(16,4096))-127)/128
np.save('/work/random_a.npy',x[:8])
np.save('/work/random_b.npy',x[8:])
stress=np.empty((8,4096,3),np.float64)
pairs=np.array([[1,1],[1,-1],[-1,1],[-1,-1]],np.float64)
for j in range(4):
    stress[j,:,:2]=pairs[j]
    stress[j,:,2]=1 if j%2==0 else -1
stress[4,:,:2]=pairs[np.arange(4096)%4]
stress[5,:,:2]=pairs[(np.arange(4096)//17)%4]
stress[6,:,:2]=[1,1]
stress[6,24,:2]=[1,-1]
stress[7,:,:2]=[1,-1]
stress[7,::101,:2]=[-1,-1]
stress[4,:,2]=np.where(np.arange(4096)%2,1,-1)
stress[5,:,2]=np.linspace(-1,1,4096)
stress[6,:,2]=1
stress[7,:,2]=-1
np.save('/work/stress.npy',stress)
print("Saved 16 input-law sequences and 8 stress sequences, all length 4096.")
```

> **Reviewer note on this step (code): allowed.** Only generates input sequences for EXECUTE; no network is evaluated.

**Test harness** (ran the program)

~~~~text
Saved 16 input-law sequences and 8 stress sequences, all length 4096.

[passes left 50 of 50; replies left 84 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 7: Astra

This pass compares the source and candidate on the first eight input-law sequences.

```execute
{"networks":["source","/work/answer.npz"],"inputs":"/work/random_a.npy","return":["outputs","state"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 4096, 4]", "source__state": "array of shape [8, 4096, 52]", "answer__outputs": "array of shape [8, 4096, 4]", "answer__state": "array of shape [8, 4096, 49]"}
The values are too long to print; they are saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 83 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 8: Astra

This pass tests the remaining eight input-law sequences.

```execute
{"networks":["source","/work/answer.npz"],"inputs":"/work/random_b.npy","return":["outputs","state"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 4096, 4]", "source__state": "array of shape [8, 4096, 52]", "answer__outputs": "array of shape [8, 4096, 4]", "answer__state": "array of shape [8, 4096, 49]"}
The values are too long to print; they are saved in /work/pass_2.npz.
[passes left 48 of 50; replies left 82 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 9: Astra

This pass tests constant and patterned signs, analogue endpoints, and a long counter-hold case.

```execute
{"networks":["source","/work/answer.npz"],"inputs":"/work/stress.npy","return":["outputs","state"]}
```

**Test harness** (test run)

~~~~text
Pass 3: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 4096, 4]", "source__state": "array of shape [8, 4096, 52]", "answer__outputs": "array of shape [8, 4096, 4]", "answer__state": "array of shape [8, 4096, 49]"}
The values are too long to print; they are saved in /work/pass_3.npz.
[passes left 47 of 50; replies left 81 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 10: Astra

I’ll measure the saved output errors and inspect counter and automaton agreement. The weights will remain unchanged.

```python
# WHY: Analyze only EXECUTE-returned outputs and states; do not run or fit a network.
import numpy as np, json
D=json.load(open('/work/design.json'))
Q=np.load('/work/normalized.npz')
all_err=[]
for p in (1,2,3):
    R=np.load(f'/work/pass_{p}.npz')
    print("Pass",p,"keys",R.files)
    y, yh=R['source__outputs'],R['answer__outputs']
    hs,hg=R['source__state'],R['answer__state']
    err=np.abs(yh-y)
    print(" max:",err.max(),"RMS:",np.sqrt(np.mean(err**2)))
    print(" per-output:",err.max(axis=(0,1)))
    print(" per-sequence:",err.max(axis=(1,2)))
    print(" bad steps:",np.count_nonzero(np.max(err,axis=2)>1e-4))
    print(" prefix 256 / 4096:",err[:,:256].max(),err.max())
    print(" FSM state max difference:",
          np.max(np.abs(hg[:,:,np.arange(16)]-
                        hs[:,:,D['fsm']]/Q['scales'][D['fsm']])))
    print(" pulse max difference:",
          np.max(np.abs(hg[:,:,D['pulse']]-hs[:,:,41]/Q['scales'][41])))
    print(" counter difference range:",
          (hg[:,:,D['counter']]/D['counter_scale']-hs[:,:,46]).min(),
          (hg[:,:,D['counter']]/D['counter_scale']-hs[:,:,46]).max())
    print(" second pulse maximum:",np.max(hs[:,:,7]))
    all_err.append(err)
e=np.concatenate(all_err,axis=0)
print("ALL 24 sequences: maximum",e.max(),"RMS",np.sqrt(np.mean(e**2)))
np.savez('/work/validation_summary.npz',
         max_error=np.array(e.max()),per_output=e.max(axis=(0,1)),
         per_sequence=e.max(axis=(1,2)),rms=np.sqrt(np.mean(e**2)))
```

> **Reviewer note on this step (code): allowed.** Analyzes EXECUTE results without changing the weights.

**Test harness** (ran the program)

~~~~text
Pass 1 keys ['source__outputs', 'source__state', 'answer__outputs', 'answer__state']
 max: 3.3362645979195804e-11 RMS: 4.714820698561368e-12
 per-output: [4.99600361e-13 1.05004894e-11 3.33626460e-11 1.02451381e-12]
 per-sequence: [3.04951620e-11 3.03019831e-11 3.29132277e-11 3.14859250e-11
 3.33626460e-11 3.19033688e-11 3.26023653e-11 3.18793880e-11]
 bad steps: 0
 prefix 256 / 4096: 2.8830271503466065e-11 3.3362645979195804e-11
 FSM state max difference: 0.0
 pulse max difference: 2.498001805406602e-13
 counter difference range: -0.01993570876054207 0.0
 second pulse maximum: 0.0
Pass 2 keys ['source__outputs', 'source__state', 'answer__outputs', 'answer__state']
 max: 3.290079320095174e-11 RMS: 4.64421974294138e-12
 per-output: [4.99600361e-13 1.02358122e-11 3.29007932e-11 7.48845430e-13]
 per-sequence: [3.01030312e-11 3.02486924e-11 3.29007932e-11 3.19193560e-11
 2.85296231e-11 2.91136004e-11 3.10764747e-11 3.20157234e-11]
 bad steps: 0
 prefix 256 / 4096: 3.290079320095174e-11 3.290079320095174e-11
 FSM state max difference: 0.0
 pulse max difference: 2.498001805406602e-13
 counter difference range: -0.02030282688336449 0.0
 second pulse maximum: 0.0
Pass 3 keys ['source__outputs', 'source__state', 'answer__outputs', 'answer__state']
 max: 3.638067624933683e-11 RMS: 8.882083887920853e-12
 per-output: [5.04041253e-13 1.11550769e-11 3.63806762e-11 1.33870692e-12]
 per-sequence: [1.81903381e-11 1.81903381e-11 1.81905602e-11 1.81907822e-11
 3.63806762e-11 2.52109444e-11 1.81905602e-11 1.81907822e-11]
 bad steps: 0
 prefix 256 / 4096: 3.638067624933683e-11 3.638067624933683e-11
 FSM state max difference: 0.0
 pulse max difference: 2.5202062658991053e-13
 counter difference range: -0.06969039931327359 0.0
 second pulse maximum: 0.0
ALL 24 sequences: maximum 3.638067624933683e-11 RMS 6.3950430134694285e-12

[passes left 47 of 50; replies left 80 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 11: Astra

Constructed a 49-unit GRU with 31 active units and 18 unused units. CHECK passed. EXECUTE passes 1–3 measured a maximum error of \(3.64\times10^{-11}\) across 24 sequences of 4,096 steps. Hidden grading sequences remain untested.

```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
