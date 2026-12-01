# Conversation: Rewrite a hand-built sequence network as a GRU (256 steps), case 06

| | |
|---|---|
| Task | [Rewrite a hand-built sequence network as a GRU](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 10 |
| Test runs used | 2 of 50 |
| Thinking time | 9 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver read the sparse source weights, recovered each unit's power-of-two scale by hand and normalized the equations. It identified a 16-unit automaton, a startup pulse, counters modulo 85 and 109 with carry units, a 3-tap delay line, a gated read and three hold registers. It then wrote a 45-unit GRU in code: booleanized automaton and carry units (gain K=80, candidate bias 32 to saturate tanh), counters stored at small amplitude in tanh's near-linear range, analogue values scaled by 2^-18 and update gates that hold or load on carry or pulse events, with analytic bounds for drift (0.305 over 256 steps) and analogue error (6e-11).

**Rule check (followed the rules):** The GRU was built analytically from the source weights and checked only through EXECUTE passes. The weights were never changed in response to pass results.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the weights to identify the automaton, counters, and analogue registers, then build the GRU analytically without fitting to network behavior.

```python
# WHY: Inspect the supplied weight arrays and their sparse structure; no network is evaluated.
import numpy as np
print(type(W))
if hasattr(W, "keys"):
    print(list(W.keys()))
    for k in W:
        a = W[k]
        print(k, getattr(a, "shape", None))
else:
    print(getattr(W, "shape", None))
```

> **Reviewer note on this step (code): allowed.** This block only lists the array names and shapes.

**Test harness** (ran the program)

~~~~text
<class 'dict'>
['W', 'U', 'b', 'V', 'c']
W (42, 42)
U (42, 3)
b (42,)
V (4, 42)
c (4,)

[passes left 50 of 50; replies left 89 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 2: Astra

I’ll list the nonzero coefficients to recover the construction beneath the permutation and rescaling.

```python
# WHY: Read sparse weight equations and output coefficients to reverse the hidden-unit permutation/scaling.
import numpy as np
np.savez("/work/source_weights.npz", **W)
for i in range(42):
    print(f"{i:2d}: b={W['b'][i]:g} U={W['U'][i]} W=",
          [(int(j),float(W['W'][i,j])) for j in np.flatnonzero(W['W'][i])],
          " V=", W['V'][:,i])
print("c", W["c"])
```

> **Reviewer note on this step (code): allowed.** This block prints the nonzero weight entries and runs no network.

**Test harness** (ran the program)

~~~~text
 0: b=0 U=[0. 0. 0.] W= [(0, 1.0), (25, 0.0625), (32, -0.0625)]  V= [-3. -2.  0.  0.]
 1: b=-0.0625 U=[-0.03125 -0.03125  0.     ] W= [(5, 0.0625), (9, 0.0625), (14, 0.0625), (35, 0.5)]  V= [  0. -16.  32.   0.]
 2: b=0 U=[0. 0. 0.] W= [(31, 1.0)]  V= [0.    0.125 0.125 0.   ]
 3: b=0 U=[0. 0. 0.] W= [(6, 4.0)]  V= [ 0.     -0.0625 -0.0625  0.    ]
 4: b=-0.5 U=[0. 0. 0.] W= [(1, 8.0), (3, 0.0625), (10, 0.0625), (22, 2.0), (23, 0.03125)]  V= [0. 0. 0. 1.]
 5: b=-1 U=[ 0.5 -0.5  0. ] W= [(17, 2.0), (18, 0.125), (29, 0.125), (33, 8.0)]  V= [ 0. -1. -1.  0.]
 6: b=0 U=[0. 0. 0.] W= [(34, 0.5)]  V= [0. 0. 0. 0.]
 7: b=-0.25 U=[0. 0. 0.] W= [(21, 0.5), (26, 0.03125)]  V= [-8.  0.  0.  0.]
 8: b=-432 U=[0. 0. 0.] W= [(8, -109.0), (16, 1.0), (32, 0.5)]  V= [ 0.5    0.     0.    -0.125]
 9: b=-1 U=[-0.5  0.5  0. ] W= [(5, 1.0), (9, 1.0), (14, 1.0), (35, 8.0)]  V= [ 0. -1. -1.  0.]
10: b=-8 U=[-4.  4.  0.] W= [(11, 8.0), (37, 64.0), (38, 4.0), (40, 2.0)]  V= [ 0.    -0.125  0.25   0.   ]
11: b=-1 U=[ 0.5 -0.5  0. ] W= [(11, 1.0), (37, 8.0), (38, 0.5), (40, 0.25)]  V= [0. 0. 2. 0.]
12: b=0.0625 U=[0. 0. 0.] W= []  V= [0. 0. 0. 0.]
13: b=-0.5 U=[0. 0. 0.] W= [(1, 8.0), (2, 0.125), (10, 0.0625), (22, 2.0), (23, 0.03125)]  V= [ 0.  0.  0. -1.]
14: b=-1 U=[0.5 0.5 0. ] W= [(17, 2.0), (18, 0.125), (29, 0.125), (33, 8.0)]  V= [ 0. -1. -1.  0.]
15: b=0 U=[0. 0. 0.] W= [(8, -0.0625), (15, 1.0), (30, 0.015625)]  V= [6. 4. 0. 4.]
16: b=0 U=[0. 0. 0.] W= [(8, -109.0), (16, 1.0), (32, 0.5)]  V= [0. 0. 0. 0.]
17: b=-0.5 U=[ 0.25 -0.25  0.  ] W= [(5, 0.5), (9, 0.5), (14, 0.5), (35, 4.0)]  V= [0. 0. 2. 0.]
18: b=0 U=[-4. -4.  0.] W= [(1, 128.0), (10, 1.0), (12, -128.0), (22, 32.0), (23, 0.5)]  V= [0.    0.    0.125 0.   ]
19: b=-16 U=[0. 0. 0.] W= [(8, 4.0), (31, 4.0)]  V= [-0.09375 -0.0625   0.      -0.0625 ]
20: b=0 U=[0. 0. 0.] W= [(8, -0.25), (19, 0.0625), (20, 1.0)]  V= [-1.5 -1.   0.  -1. ]
21: b=0.5 U=[0. 0. 0.] W= [(12, -8.0)]  V= [0. 0. 0. 0.]
22: b=0 U=[0.125 0.125 0.   ] W= [(1, 4.0), (10, 0.03125), (12, -4.0), (22, 1.0), (23, 0.015625)]  V= [ 0. -4.  8.  0.]
23: b=-16 U=[8. 8. 0.] W= [(5, 16.0), (9, 16.0), (14, 16.0), (35, 128.0)]  V= [ 0.     -0.0625  0.125   0.    ]
24: b=0 U=[0. 0. 0.] W= [(21, -32.0), (24, 1.0), (28, 8.0)]  V= [0.125 0.    0.    0.   ]
25: b=-8 U=[0. 0. 0.] W= [(6, 4.0), (32, 1.0)]  V= [-0.1875 -0.125   0.      0.    ]
26: b=0 U=[ 0.  0. -8.] W= []  V= [0. 0. 0. 0.]
27: b=0 U=[0. 0. 0.] W= [(7, 4.0), (21, -2.0), (27, 1.0)]  V= [-2.  0.  0.  0.]
28: b=-2 U=[0. 0. 0.] W= [(21, 4.0), (34, 0.5)]  V= [1. 0. 0. 0.]
29: b=-8 U=[4. 4. 0.] W= [(11, 8.0), (37, 64.0), (38, 4.0), (40, 2.0)]  V= [0.    0.    0.125 0.   ]
30: b=-16 U=[0. 0. 0.] W= [(6, 8.0), (8, 4.0)]  V= [0.09375 0.0625  0.      0.0625 ]
31: b=0 U=[0. 0. 0.] W= [(26, 0.5)]  V= [0. 0. 0. 0.]
32: b=-672 U=[0. 0. 0.] W= [(1, 128.0), (10, 1.0), (17, 16.0), (18, 1.0), (22, 32.0), (23, 0.5), (29, 1.0), (32, -85.0), (33, 64.0), (41, 1.0)]  V= [ 0.    -0.125 -0.125  0.   ]
33: b=0 U=[-0.0625 
... [1020 more characters in messages.jsonl]
~~~~

### Step 3: Astra

The weights reveal a four-state automaton, counters modulo 85 and 109, and three signed sample-and-hold registers. I’ll use saturated GRU gates for the discrete logic and small-amplitude states for the analogue values. Only counter carry bits affect the outputs.

```python
# WHY: Normalize the source equations using scales recovered from its weights, to verify the analytic decomposition.
import numpy as np
q=np.load("/work/source_weights.npz")
s=np.ones(42)
scales={0:.5,1:.0625,2:4,3:8,4:.5,5:1,6:2,7:.25,8:4,9:1,
10:8,11:1,12:.0625,13:.5,14:1,15:.25,16:4,17:.5,18:8,19:16,
20:1,21:.5,22:.25,23:16,24:16,25:8,26:8,27:1,28:2,29:8,
30:16,31:4,32:8,33:.125,34:4,35:.125,36:4,37:.125,38:2,39:8,40:4,41:8}
for i,v in scales.items(): s[i]=v
A=q["W"]*s[None,:]/s[:,None]
B=q["U"]/s[:,None]
b=q["b"]/s
V=q["V"]*s[None,:]
groups=[[1,10,22,23],[5,9,14,35],[17,18,29,33],[11,37,38,40]]
names={12:"flag",21:"startup_pulse",34:"x+",26:"x-",6:"delay1+",31:"delay1-",
3:"delay2+",2:"delay2-",4:"gated+",13:"gated-",41:"count85",32:"carry85",
16:"count109",8:"carry109",24:"once_acc+",27:"once_acc-",28:"once_load+",7:"once_load-",
0:"reg85_acc+",36:"reg85_acc-",25:"reg85_load+",39:"reg85_load-",
15:"reg109_acc+",20:"reg109_acc-",30:"reg109_load+",19:"reg109_load-"}
for g,inds in enumerate(groups):
    for i in inds: names[i]=f"G{g}_{i}"
for i in range(42):
    print(names[i],": bias",b[i],"input",B[i].tolist(),
          "recurrent",[(names[j],A[i,j]) for j in np.flatnonzero(A[i])],
          "output",V[:,i].tolist())
np.savez("/work/normalized_source.npz",W=A,U=B,b=b,V=V,c=q["c"],scales=s)
```

> **Reviewer note on this step (code): allowed.** This block undoes the power-of-two rescaling using weights alone and evaluates no input.

**Test harness** (ran the program)

~~~~text
reg85_acc+ : bias 0.0 input [0.0, 0.0, 0.0] recurrent [('reg85_acc+', np.float64(1.0)), ('reg85_load+', np.float64(1.0)), ('carry85', np.float64(-1.0))] output [-1.5, -1.0, 0.0, 0.0]
G0_1 : bias -1.0 input [-0.5, -0.5, 0.0] recurrent [('G1_5', np.float64(1.0)), ('G1_9', np.float64(1.0)), ('G1_14', np.float64(1.0)), ('G1_35', np.float64(1.0))] output [0.0, -1.0, 2.0, 0.0]
delay2- : bias 0.0 input [0.0, 0.0, 0.0] recurrent [('delay1-', np.float64(1.0))] output [0.0, 0.5, 0.5, 0.0]
delay2+ : bias 0.0 input [0.0, 0.0, 0.0] recurrent [('delay1+', np.float64(1.0))] output [0.0, -0.5, -0.5, 0.0]
gated+ : bias -1.0 input [0.0, 0.0, 0.0] recurrent [('G0_1', np.float64(1.0)), ('delay2+', np.float64(1.0)), ('G0_10', np.float64(1.0)), ('G0_22', np.float64(1.0)), ('G0_23', np.float64(1.0))] output [0.0, 0.0, 0.0, 0.5]
G1_5 : bias -1.0 input [0.5, -0.5, 0.0] recurrent [('G2_17', np.float64(1.0)), ('G2_18', np.float64(1.0)), ('G2_29', np.float64(1.0)), ('G2_33', np.float64(1.0))] output [0.0, -1.0, -1.0, 0.0]
delay1+ : bias 0.0 input [0.0, 0.0, 0.0] recurrent [('x+', np.float64(1.0))] output [0.0, 0.0, 0.0, 0.0]
once_load- : bias -1.0 input [0.0, 0.0, 0.0] recurrent [('startup_pulse', np.float64(1.0)), ('x-', np.float64(1.0))] output [-2.0, 0.0, 0.0, 0.0]
carry109 : bias -108.0 input [0.0, 0.0, 0.0] recurrent [('carry109', np.float64(-109.0)), ('count109', np.float64(1.0)), ('carry85', np.float64(1.0))] output [2.0, 0.0, 0.0, -0.5]
G1_9 : bias -1.0 input [-0.5, 0.5, 0.0] recurrent [('G1_5', np.float64(1.0)), ('G1_9', np.float64(1.0)), ('G1_14', np.float64(1.0)), ('G1_35', np.float64(1.0))] output [0.0, -1.0, -1.0, 0.0]
G0_10 : bias -1.0 input [-0.5, 0.5, 0.0] recurrent [('G3_11', np.float64(1.0)), ('G3_37', np.float64(1.0)), ('G3_38', np.float64(1.0)), ('G3_40', np.float64(1.0))] output [0.0, -1.0, 2.0, 0.0]
G3_11 : bias -1.0 input [0.5, -0.5, 0.0] recurrent [('G3_11', np.float64(1.0)), ('G3_37', np.float64(1.0)), ('G3_38', np.float64(1.0)), ('G3_40', np.float64(1.0))] output [0.0, 0.0, 2.0, 0.0]
flag : bias 1.0 input [0.0, 0.0, 0.0] recurrent [] output [0.0, 0.0, 0.0, 0.0]
gated- : bias -1.0 input [0.0, 0.0, 0.0] recurrent [('G0_1', np.float64(1.0)), ('delay2-', np.float64(1.0)), ('G0_10', np.float64(1.0)), ('G0_22', np.float64(1.0)), ('G0_23', np.float64(1.0))] output [0.0, 0.0, 0.0, -0.5]
G1_14 : bias -1.0 input [0.5, 0.5, 0.0] recurrent [('G2_17', np.float64(1.0)), ('G2_18', np.float64(1.0)), ('G2_29', np.float64(1.0)), ('G2_33', np.float64(1.0))] output [0.0, -1.0, -1.0, 0.0]
reg109_acc+ : bias 0.0 input [0.0, 0.0, 0.0] recurrent [('carry109', np.float64(-1.0)), ('reg109_acc+', np.float64(1.0)), ('reg109_load+', np.float64(1.0))] output [1.5, 1.0, 0.0, 1.0]
count109 : bias 0.0 input [0.0, 0.0, 0.0] recurrent [('carry109', np.float64(-109.0)), ('count109', np.float64(1.0)), ('carry85', np.float64(1.0))] output [0.0, 0.0, 0.0, 0.0]
G2_17 : bias -1.0 input [0.5, -0.5, 0.0] recurrent [('G1_5', np.float64(1.0)), ('G1_9', np.float64(1.0)), ('G1_14', np.float64(1
... [4552 more characters in messages.jsonl]
~~~~

### Step 4: Astra

The counter-scale bound keeps its drift below 0.306 over 256 steps, leaving enough margin for exact carry decisions. The analogue scale gives a conservative output-error bound below \(7\times10^{-11}\), apart from floating-point rounding. I’ll now write this fixed design and prepare test inputs.

```python
# WHY: Construct the GRU directly from the normalized weight equations and analytic bounds; generate inputs without evaluating either network.
import numpy as np, json
q=np.load("/work/normalized_source.npz")
H=45
K=80.0
ea=2.0**-18
ec=5.0*2.0**-16
Wi=np.zeros((3*H,3),dtype=np.float64)
Wh=np.zeros((3*H,H),dtype=np.float64)
bi=np.zeros(3*H,dtype=np.float64)
bh=np.zeros(3*H,dtype=np.float64)
Vo=np.zeros((4,H),dtype=np.float64)
bi[:H]=64.0                 # reset = 1 by default
bi[H:2*H]=-64.0             # update = 0 by default

groups=[[1,10,22,23],[5,9,14,35],[17,18,29,33],[11,37,38,40]]
auto=sum(groups,[])
mapping={old:i for i,old in enumerate(auto)}
flag,pulse=16,17
C,P,D,Q=18,19,20,21
d0,d1,d2,read,once,regC,regD=22,23,24,25,26,27,28
mapping[12]=flag
mapping[21]=pulse

# Booleanized source transition units: source preactivation is 1 or <=0.
for old in auto+[21]:
    i=mapping[old]
    Wi[i]=K*q["U"][old]
    bi[i]=K*(q["b"][old]-.5)
    for j in np.flatnonzero(q["W"][old]):
        Wh[i,mapping[int(j)]]=K*q["W"][old,j]
    bh[2*H+i]=32.0
    Vo[:,i]=q["V"][:,old]
bi[2*H+flag]=32.0

# Small-amplitude counter and saturated carry bit, modulus 85.
trigger=[mapping[i] for i in groups[0]+groups[2]]
Wh[2*H+C,C]=1.0
Wh[2*H+C,trigger]=ec
Wh[2*H+C,P]=-85.0*ec
bi[P]=-84.5*K
Wh[P,C]=K/ec
Wh[P,trigger]=K
Wh[P,P]=-85.0*K
bh[2*H+P]=32.0

# Cascaded modulus-109 counter.
Wh[2*H+D,D]=1.0
Wh[2*H+D,P]=ec
Wh[2*H+D,Q]=-109.0*ec
bi[Q]=-108.5*K
Wh[Q,D]=K/ec
Wh[Q,P]=K
Wh[Q,Q]=-109.0*K
bh[2*H+Q]=32.0
Vo[:,P]=q["V"][:,32]
Vo[:,Q]=q["V"][:,8]

# Signed analogue delay line and automaton-gated read.
Wi[2*H+d0,2]=ea
Wh[2*H+d1,d0]=1.0
Wh[2*H+d2,d1]=1.0
bi[read]=-.5*K
Wh[read,[mapping[i] for i in groups[0]]]=K
Wh[2*H+read,d2]=1.0

# Exact-hold update gates. Candidate reads a delayed signed sample.
for i,event,datum in [(once,pulse,d0),(regC,P,d1),(regD,Q,d1)]:
    bi[H+i]=.5*K
    Wh[H+i,event]=-K
    Wh[2*H+i,datum]=1.0

Vo[:,d2]=np.array([0,-.5,-.5,0])/ea
Vo[:,read]=np.array([0,0,0,.5])/ea
Vo[:,once]=np.array([2,0,0,0])/ea
Vo[:,regC]=np.array([-1.5,-1,0,0])/ea
Vo[:,regD]=np.array([1.5,1,0,1])/ea

weights=dict(W_ih=Wi,W_hh=Wh,b_ih=bi,b_hh=bh,V=Vo,c=q["c"].copy())
assert all(a.dtype==np.float64 and np.isfinite(a).all() and np.max(np.abs(a))<=2**20
           for a in weights.values())
np.savez("/work/answer.npz",**weights)
with open("/work/design.json","w") as f:
    json.dump(dict(auto=auto,mapping=mapping,flag=flag,pulse=pulse,C=C,P=P,D=D,Q=Q,
                   d0=d0,d1=d1,d2=d2,read=read,once=once,regC=regC,regD=regD,
                   analogue_scale=ea,counter_scale=ec,slope=K),f,indent=2)
print("Maximum weight:",max(np.max(np.abs(a)) for a in weights.values()))
bound=256*ec**2*85**3/3
print("Counter drift bound:",bound)
print("Minimum true-carry reset preactivation:",K*(.5-bound))
print("Analogue output bound:",(13/3)*ea**2)

rng=np.random.default_rng(502105)
x=np.empty((8,256,3),dtype=np.float64)
x[:,:,:2]=2*rng.integers(0,2,size=(8,256,2))-1
x[:,:,2]=(2*rng.integers(0,128,size=(8,256))-127)/128
np.save("/work/random_inputs.npy",x)

stress=np.empty((8,256,3),dtype=np.float64)
for i,(a,b) in enumerate([(1,1),(1,-1),(-1,1),(-1,-1)]):
    stress[i,:,0]=a
    stress[i,:,1]=b
    stress[i,:,2]=np.where(np.arange(256)%2,1.,-1.)
stress[4:,:,:2]=2*rng.integers(0,2,size=(4,256,2))-1
stress[4,:,2]=1.
stress[5,:,2]=-1.
stress[6,:,2]=np.linspace(-1,1,256)
stress[7,:,2]=(2*rng.integers(0,128,size=256)-127)/128
np.save("/work/stress_inputs.npy",stress)
print("Wrote answer.npz and two input sets; no networks evaluated.")
```

> **Reviewer note on this step (code): allowed.** The GRU is built analytically from the source weights, the error bounds are analytic, and the inputs are only generated, not run through any network.

> **Reviewer note on this step (text): allowed.** These are analytic error bounds with no forward pass on any specific input.

**Test harness** (ran the program)

~~~~text
Maximum weight: 1048576.0
Counter drift bound: 0.3050391872723897
Minimum true-carry reset preactivation: 15.596865018208824
Analogue output bound: 6.305829932292302e-11
Wrote answer.npz and two input sets; no networks evaluated.

[passes left 50 of 50; replies left 86 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 5: Astra

The 45-unit file is written, with all weights within the limit. I’ll check its format before testing it through EXECUTE.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 50 of 50; replies left 85 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 6: Astra

I’ll compare the unchanged GRU against the source on eight 256-step sequences drawn from the stated input law.

```execute
{"networks":["source","/work/answer.npz"],"inputs":"/work/random_inputs.npy","return":["outputs","state"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 256, 4]", "source__state": "array of shape [8, 256, 42]", "answer__outputs": "array of shape [8, 256, 4]", "answer__state": "array of shape [8, 256, 45]"}
The values are too long to print; they are saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 84 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 7: Astra

I’ll measure Pass 1’s output errors and compare its recorded discrete states. This analysis will not change the weights.

```python
# WHY: Compare saved EXECUTE results for the already-built candidate; no network execution or fitting.
import numpy as np, json
p=np.load("/work/pass_1.npz")
print("Saved keys:",p.files)
err=p["answer__outputs"]-p["source__outputs"]
print("Maximum absolute error:",np.max(np.abs(err)))
print("Per-output maxima:",np.max(np.abs(err),axis=(0,1)))
print("Per-sequence maxima:",np.max(np.abs(err),axis=(1,2)))
print("RMS:",np.sqrt(np.mean(err**2)))
print("Steps above tolerance:",np.sum(np.any(np.abs(err)>1e-4,axis=2)))
m=json.load(open("/work/design.json"))
s=np.load("/work/normalized_source.npz")["scales"]
hs=p["source__state"]/s
hc=p["answer__state"]
print("Automaton-state maximum discrepancy:",
      np.max(np.abs(hc[:,:,:16]-hs[:,:,m["auto"]])))
for old,new,name in [(12,m["flag"],"flag"),(21,m["pulse"],"pulse"),
                     (32,m["P"],"carry85"),(8,m["Q"],"carry109")]:
    print(name,"max discrepancy",np.max(np.abs(hc[:,:,new]-hs[:,:,old])),
          "source activations",np.count_nonzero(hs[:,:,old]))
print("Counter85 unscaled discrepancy:",
      np.max(np.abs(hc[:,:,m["C"]]/m["counter_scale"]-hs[:,:,41])))
```

> **Reviewer note on this step (code): allowed.** This block analyzes EXECUTE results for an existing candidate and changes no weights.

**Test harness** (ran the program)

~~~~text
Saved keys: ['source__outputs', 'source__state', 'answer__outputs', 'answer__state']
Maximum absolute error: 3.2654323689484954e-11
Per-output maxima: [3.26543237e-11 2.13202789e-11 7.10675963e-12 9.47575352e-12]
Per-sequence maxima: [3.26543237e-11 1.04640741e-11 9.47575352e-12 1.13340448e-11
 9.47575352e-12 9.47575352e-12 1.49567025e-11 1.25086608e-11]
RMS: 5.524100998135137e-12
Steps above tolerance: 0
Automaton-state maximum discrepancy: 0.0
flag max discrepancy 0.0 source activations 2048
pulse max discrepancy 0.0 source activations 8
carry85 max discrepancy 0.0 source activations 8
carry109 max discrepancy 0.0 source activations 0
Counter85 unscaled discrepancy: 0.0572142470093695

[passes left 49 of 50; replies left 83 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 8: Astra

Pass 1’s largest output error was \(3.27\times10^{-11}\); automaton and carry states matched exactly. I’ll now test the unchanged file on the prepared constant-sign and analogue-endpoint sequences.

```execute
{"networks":["source","/work/answer.npz"],"inputs":"/work/stress_inputs.npy","return":["outputs","state"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 256, 4]", "source__state": "array of shape [8, 256, 42]", "answer__outputs": "array of shape [8, 256, 4]", "answer__state": "array of shape [8, 256, 45]"}
The values are too long to print; they are saved in /work/pass_2.npz.
[passes left 48 of 50; replies left 82 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 9: Astra

I’ll summarize Pass 2 and verify that the submitted file still has the required schema and weight limits.

```python
# WHY: Summarize saved EXECUTE measurements and inspect the unchanged submission file; no network is run or fitted.
import numpy as np, json, hashlib
m=json.load(open("/work/design.json"))
s=np.load("/work/normalized_source.npz")["scales"]
global_max=0.0
for run in [1,2]:
    p=np.load(f"/work/pass_{run}.npz")
    e=p["answer__outputs"]-p["source__outputs"]
    global_max=max(global_max,float(np.max(np.abs(e))))
    print(f"Pass {run}:")
    print("  max absolute error",np.max(np.abs(e)))
    print("  per-output maxima",np.max(np.abs(e),axis=(0,1)))
    print("  per-sequence maxima",np.max(np.abs(e),axis=(1,2)))
    print("  RMS",np.sqrt(np.mean(e**2)))
    print("  failing steps",np.count_nonzero(np.any(np.abs(e)>1e-4,axis=2)))
    a=p["answer__state"]
    h=p["source__state"]/s
    print("  automaton discrepancy",np.max(np.abs(a[:,:,:16]-h[:,:,m["auto"]])))
    print("  carry85 discrepancy",np.max(np.abs(a[:,:,m["P"]]-h[:,:,32])))
    print("  carry109 discrepancy",np.max(np.abs(a[:,:,m["Q"]]-h[:,:,8])))
    print("  carry85 counts per sequence",np.count_nonzero(h[:,:,32],axis=1))
f="/work/answer.npz"
w=np.load(f)
expected={"W_ih":(135,3),"W_hh":(135,45),"b_ih":(135,),
          "b_hh":(135,),"V":(4,45),"c":(4,)}
assert set(w.files)==set(expected)
for k,shape in expected.items():
    assert w[k].shape==shape and w[k].dtype==np.float64
    assert np.isfinite(w[k]).all() and np.max(np.abs(w[k]))<=2**20
print("Overall measured maximum:",global_max)
print("Submission SHA256:",hashlib.sha256(open(f,"rb").read()).hexdigest())
```

> **Reviewer note on this step (code): allowed.** This block summarizes the saved passes and checks the file format, with no execution or fitting.

**Test harness** (ran the program)

~~~~text
Pass 1:
  max absolute error 3.2654323689484954e-11
  per-output maxima [3.26543237e-11 2.13202789e-11 7.10675963e-12 9.47575352e-12]
  per-sequence maxima [3.26543237e-11 1.04640741e-11 9.47575352e-12 1.13340448e-11
 9.47575352e-12 9.47575352e-12 1.49567025e-11 1.25086608e-11]
  RMS 5.524100998135137e-12
  failing steps 0
  automaton discrepancy 0.0
  carry85 discrepancy 0.0
  carry109 discrepancy 0.0
  carry85 counts per sequence [1 1 1 1 1 1 1 1]
Pass 2:
  max absolute error 4.1230574510109363e-11
  per-output maxima [4.12305745e-11 2.18280949e-11 7.27601313e-12 9.70135083e-12]
  per-sequence maxima [4.12305745e-11 1.94027017e-11 2.18280949e-11 2.18280949e-11
 2.18280949e-11 2.18280949e-11 1.95985450e-11 1.19815269e-11]
  RMS 1.1115253938439257e-11
  failing steps 0
  automaton discrepancy 0.0
  carry85 discrepancy 0.0
  carry109 discrepancy 0.0
  carry85 counts per sequence [3 0 2 2 1 1 1 1]
Overall measured maximum: 4.1230574510109363e-11
Submission SHA256: 2e28a26af8d01713ddef356a3873f9b4a9287cc208bb63dffb8969ebaabe777b

[passes left 48 of 50; replies left 81 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 10: Astra

Submitting the 45-unit GRU with saturated logic and scaled analogue storage. CHECK passed. EXECUTE Passes 1–2 measured maximum error \(4.13\times10^{-11}\), supporting the analytic error bound. Hidden grading sequences were not tested.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
