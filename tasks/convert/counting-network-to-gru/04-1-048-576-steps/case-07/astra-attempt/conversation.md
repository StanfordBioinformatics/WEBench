# Conversation: Rewrite a hand-built sequence network as a GRU (1,048,576 steps), case 07

| | |
|---|---|
| Task | [Rewrite a hand-built sequence network as a GRU](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 9 |
| Test runs used | 2 of 50 |
| Thinking time | 11 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** From the weights it recovered the parts (automaton, counters mod 64 and mod 98, 6-stage delay line, three holds, gated read-out) and undid the power-of-two scaling by reading off a per-unit scale. It then wrote a GRU by hand: Boolean automaton and counter units (the counters stored as binary bit units) driven by gate gains G=128 and K=64, so every sigmoid and tanh gives exactly 0 or 1 in float64. Analogue values are scaled by 2^-18 so tanh acts as the identity, and holds use an update gate of exactly 1, so held values do not drift.

**Rule check (followed the rules):** The GRU was constructed analytically from the weights and verified with EXECUTE passes and an MILP over the full counter state space. No out-of-EXECUTE forward pass, fitting or search was found.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the weight structure to recover the automaton, counters, and analogue registers, then construct the GRU analytically.
```python
# WHY: Inspect only the supplied weights and their sparsity to recover the hand-built components.
import numpy as np
print(type(W))
if hasattr(W, "keys"):
    print(list(W.keys()))
    a={k:np.asarray(W[k]) for k in ["W","U","b","V","c"]}
else:
    print(dir(W))
    raise RuntimeError("Need weight-container details")
np.savez("/work/source_weights.npz", **a)
for k,v in a.items():
    print(k, v.shape, "range",v.min(),v.max())
for i in range(44):
    print(i, "b",a["b"][i], "U",a["U"][i].tolist(),
          "W",[(int(j),float(a["W"][i,j])) for j in np.flatnonzero(a["W"][i])],
          "V",a["V"][:,i].tolist())
print("c",a["c"])
```

> **Reviewer note on this step (code): allowed.** Only reads and prints the supplied weight entries and their sparsity.

**Test harness** (ran the program)

~~~~text
<class 'dict'>
['W', 'U', 'b', 'V', 'c']
W (44, 44) range -256.0 256.0
U (44, 3) range -8.0 8.0
b (44,) range -388.0 0.125
V (4, 44) range -32.0 32.0
c (4,) range 0.0 1.0
0 b 0.0 U [0.0625, 0.0625, 0.0] W [(26, 0.0078125), (29, -2.0), (36, 2.0), (37, 2.0), (40, 0.03125)] V [-16.0, -8.0, 0.0, -8.0]
1 b -1.0 U [0.0, 0.0, 0.0] W [(32, 16.0), (42, 2.0)] V [0.5, 0.0, 2.0, 0.0]
2 b -0.25 U [0.0, 0.0, 0.0] W [(13, 4.0), (32, 4.0)] V [-2.0, 0.0, -8.0, 0.0]
3 b 0.0 U [0.0, 0.0, 0.0] W [(12, 0.03125)] V [0.0, 0.0, 0.0, 0.0]
4 b 0.0 U [0.0, 0.0, 0.0] W [(0, 1.0), (4, 1.0), (16, 1.0), (21, 0.0078125), (25, 0.03125), (28, 0.03125), (31, 0.03125), (32, -128.0)] V [0.0, 0.0, 0.0, 0.0]
5 b 0.0 U [0.0, 0.0, 0.0] W [(5, 1.0), (19, 0.25), (34, -8.0)] V [0.5, 0.0, -0.5, 0.0]
6 b 0.0 U [0.0, 0.0, -1.0] W [] V [0.0, 0.0, 0.0, 0.0]
7 b 0.0 U [0.0, 0.0, 0.0] W [(39, 4.0)] V [0.0, 0.0, 0.0, 0.0]
8 b 0.0 U [0.0, 0.0, 0.0] W [(8, 1.0), (11, 8.0), (24, -0.125)] V [0.0, 4.0, 0.0, 0.0]
9 b 0.0 U [0.0, 0.0, 0.0] W [(7, 0.125)] V [-0.25, 0.0, -1.0, 0.25]
10 b 0.0 U [0.0, 0.0, 0.0] W [(10, 1.0), (24, -24.5), (32, 16.0)] V [0.0, 0.0, 0.0, 0.0]
11 b -0.0625 U [0.0, 0.0, 0.0] W [(24, 0.015625), (39, 0.015625)] V [0.0, 32.0, 0.0, 0.0]
12 b 0.0 U [0.0, 0.0, 0.0] W [(42, 32.0)] V [0.0, 0.0, 0.0, 0.0]
13 b 0.0 U [0.0, 0.0, 0.0] W [(33, 0.015625)] V [0.0, 0.0, 0.0, 0.0]
14 b 0.0 U [0.0, 0.0, 0.0] W [(14, 1.0), (23, 32.0), (24, -1.0)] V [0.0, -0.5, 0.0, 0.0]
15 b -0.5 U [0.0, 0.0, 0.0] W [(6, 0.5), (34, 4.0)] V [-1.0, 0.0, 1.0, 0.0]
16 b -0.125 U [0.0625, 0.0625, 0.0] W [(0, 1.0), (16, 1.0), (21, 0.0078125), (25, 0.03125), (28, 0.03125), (31, 0.03125)] V [-16.0, -8.0, 0.0, -8.0]
17 b 0.0 U [0.0, 0.0, 0.0] W [(13, 2.0)] V [0.0, 0.0, 0.0, 0.0]
18 b -16.0 U [-8.0, 8.0, 0.0] W [(0, 128.0), (16, 128.0), (21, 1.0), (25, 4.0), (28, 4.0), (31, 4.0)] V [0.125, 0.0625, 0.0, 0.125]
19 b -4.0 U [0.0, 0.0, 0.0] W [(33, 1.0), (34, 32.0)] V [0.125, 0.0, -0.125, 0.0]
20 b 0.0 U [0.0, 0.0, 0.0] W [(1, 4.0), (20, 1.0), (32, -64.0)] V [0.125, 0.0, 0.5, 0.0]
21 b 0.0 U [-8.0, 8.0, 0.0] W [(26, 1.0), (29, -256.0), (36, 256.0), (37, 256.0), (40, 4.0)] V [-0.125, -0.0625, 0.0, -0.0625]
22 b 0.0 U [0.03125, -0.03125, 0.0] W [(26, 0.00390625), (29, -1.0), (36, 1.0), (37, 1.0), (40, 0.015625)] V [32.0, 16.0, 0.0, 32.0]
23 b -0.125 U [0.0, 0.0, 0.0] W [(3, 0.25), (24, 0.03125)] V [0.0, -16.0, 0.0, 0.0]
24 b -388.0 U [0.0, 0.0, 0.0] W [(10, 4.0), (24, -98.0), (32, 64.0)] V [0.5, 0.25, 0.25, 0.0]
25 b -4.0 U [-2.0, 2.0, 0.0] W [(18, 0.25), (22, 64.0)] V [-0.5, -0.25, 0.0, -0.25]
26 b -16.0 U [8.0, -8.0, 0.0] W [(18, 1.0), (22, 256.0)] V [0.0, -0.0625, -0.125, -0.0625]
27 b 0.0 U [0.0, 0.0, 0.0] W [(3, 32.0)] V [0.0, 0.0, 0.0, 0.0]
28 b -4.0 U [-2.0, -2.0, 0.0] W [(0, 32.0), (16, 32.0), (21, 0.25), (25, 1.0), (28, 1.0), (31, 1.0)] V [-0.5, -0.25, 0.0, -0.25]
29 b 0.0625 U [0.0, 0.0, 0.0] W [] V [0.0, 0.0, 0.0, 0.0]
30 b -4.0 U [0.0, 0.0, 0.0] W [(9, 2.0), (18, 0.25), (22, 64.0)] V [0.0, 0.0, 0.0, 0.125]
31 b -4.0 U [
... [1306 more characters in messages.jsonl]
~~~~

### Step 2: Astra

The weights appear to encode a three-state automaton, counters with periods 64 and 98, six analogue delay stages, and three holds. I’ll use exact Boolean GRU states for the discrete parts and small-scaled analogue states; saturated update gates will preserve held values without drift.
```python
# WHY: Undo the power-of-two rescaling and display symbolic recurrences, using weights only.
import numpy as np
a=np.load("/work/source_weights.npz")
s=np.array([.125,1,.25,.5,.125,1,1,16,.5,2,1,.0625,16,.0625,4,.5,
            .125,.125,16,4,4,16,.0625,.125,4,4,16,16,4,.0625,4,4,
            .0625,4,.125,4,.0625,.0625,.0625,4,4,1,.5,.0625])
N=a["W"]*s[None,:]/s[:,None]
M=a["U"]/s[:,None]
bb=a["b"]/s
O=a["V"]*s[None,:]
names={
0:"A_C++",16:"A_A++",21:"A_C-+",25:"A_B-+",28:"A_A--",31:"A_B++",
18:"B_A-+",22:"B_C+-",26:"C_B+-",36:"C_B--",37:"C_A+-",40:"C_C--",
29:"started",34:"first_pulse",4:"count64",32:"pulse64",10:"count98",24:"pulse98",
33:"pos0",13:"pos1",17:"pos2",39:"pos3",7:"pos4",9:"pos5",
6:"neg0",42:"neg1",12:"neg2",3:"neg3",27:"neg4",41:"neg5",
19:"first_pos_gate",15:"first_neg_gate",5:"first_pos_acc",38:"first_neg_acc",
1:"count64_neg_gate",2:"count64_pos_gate",20:"count64_neg_acc",43:"count64_pos_acc",
11:"count98_pos_gate",23:"count98_neg_gate",8:"count98_pos_acc",14:"count98_neg_acc",
30:"read_pos",35:"read_neg"}
for i in sorted(names, key=lambda i:names[i]):
    print(names[i],": b=",bb[i]," U=",M[i].tolist(),
          " W=",[(names[j],N[i,j]) for j in np.flatnonzero(N[i])],
          " output=",O[:,i].tolist())
np.savez("/work/normalized_weights.npz",W=N,U=M,b=bb,V=O,c=a["c"],scale=s)
```

> **Reviewer note on this step (code): allowed.** Rescales the weights to a normalized form; no network is evaluated on any input.

**Test harness** (ran the program)

~~~~text
A_A++ : b= -1.0  U= [0.5, 0.5, 0.0]  W= [('A_C++', np.float64(1.0)), ('A_A++', np.float64(1.0)), ('A_C-+', np.float64(1.0)), ('A_B-+', np.float64(1.0)), ('A_A--', np.float64(1.0)), ('A_B++', np.float64(1.0))]  output= [-2.0, -1.0, 0.0, -1.0]
A_A-- : b= -1.0  U= [-0.5, -0.5, 0.0]  W= [('A_C++', np.float64(1.0)), ('A_A++', np.float64(1.0)), ('A_C-+', np.float64(1.0)), ('A_B-+', np.float64(1.0)), ('A_A--', np.float64(1.0)), ('A_B++', np.float64(1.0))]  output= [-2.0, -1.0, 0.0, -1.0]
A_B++ : b= -1.0  U= [0.5, 0.5, 0.0]  W= [('B_A-+', np.float64(1.0)), ('B_C+-', np.float64(1.0))]  output= [-2.0, -1.0, 0.0, -1.0]
A_B-+ : b= -1.0  U= [-0.5, 0.5, 0.0]  W= [('B_A-+', np.float64(1.0)), ('B_C+-', np.float64(1.0))]  output= [-2.0, -1.0, 0.0, -1.0]
A_C++ : b= 0.0  U= [0.5, 0.5, 0.0]  W= [('C_B+-', np.float64(1.0)), ('started', np.float64(-1.0)), ('C_B--', np.float64(1.0)), ('C_A+-', np.float64(1.0)), ('C_C--', np.float64(1.0))]  output= [-2.0, -1.0, 0.0, -1.0]
A_C-+ : b= 0.0  U= [-0.5, 0.5, 0.0]  W= [('C_B+-', np.float64(1.0)), ('started', np.float64(-1.0)), ('C_B--', np.float64(1.0)), ('C_A+-', np.float64(1.0)), ('C_C--', np.float64(1.0))]  output= [-2.0, -1.0, 0.0, -1.0]
B_A-+ : b= -1.0  U= [-0.5, 0.5, 0.0]  W= [('A_C++', np.float64(1.0)), ('A_A++', np.float64(1.0)), ('A_C-+', np.float64(1.0)), ('A_B-+', np.float64(1.0)), ('A_A--', np.float64(1.0)), ('A_B++', np.float64(1.0))]  output= [2.0, 1.0, 0.0, 2.0]
B_C+- : b= 0.0  U= [0.5, -0.5, 0.0]  W= [('C_B+-', np.float64(1.0)), ('started', np.float64(-1.0)), ('C_B--', np.float64(1.0)), ('C_A+-', np.float64(1.0)), ('C_C--', np.float64(1.0))]  output= [2.0, 1.0, 0.0, 2.0]
C_A+- : b= -1.0  U= [0.5, -0.5, 0.0]  W= [('A_C++', np.float64(1.0)), ('A_A++', np.float64(1.0)), ('A_C-+', np.float64(1.0)), ('A_B-+', np.float64(1.0)), ('A_A--', np.float64(1.0)), ('A_B++', np.float64(1.0))]  output= [0.0, -1.0, -2.0, -1.0]
C_B+- : b= -1.0  U= [0.5, -0.5, 0.0]  W= [('B_A-+', np.float64(1.0)), ('B_C+-', np.float64(1.0))]  output= [0.0, -1.0, -2.0, -1.0]
C_B-- : b= -1.0  U= [-0.5, -0.5, 0.0]  W= [('B_A-+', np.float64(1.0)), ('B_C+-', np.float64(1.0))]  output= [0.0, -1.0, -2.0, -1.0]
C_C-- : b= 0.0  U= [-0.5, -0.5, 0.0]  W= [('C_B+-', np.float64(1.0)), ('started', np.float64(-1.0)), ('C_B--', np.float64(1.0)), ('C_A+-', np.float64(1.0)), ('C_C--', np.float64(1.0))]  output= [0.0, -1.0, -2.0, -1.0]
count64 : b= 0.0  U= [0.0, 0.0, 0.0]  W= [('A_C++', np.float64(1.0)), ('count64', np.float64(1.0)), ('A_A++', np.float64(1.0)), ('A_C-+', np.float64(1.0)), ('A_B-+', np.float64(1.0)), ('A_A--', np.float64(1.0)), ('A_B++', np.float64(1.0)), ('pulse64', np.float64(-64.0))]  output= [0.0, 0.0, 0.0, 0.0]
count64_neg_acc : b= 0.0  U= [0.0, 0.0, 0.0]  W= [('count64_neg_gate', np.float64(1.0)), ('count64_neg_acc', np.float64(1.0)), ('pulse64', np.float64(-1.0))]  output= [0.5, 0.0, 2.0, 0.0]
count64_neg_gate : b= -1.0  U= [0.0, 0.0, 0.0]  W= [('pulse64', np.float64(1.0)), ('neg1', np.float64(1.0))]  output= [0.5, 0.0, 2.0, 0.0]
count64_pos_a
... [3945 more characters in messages.jsonl]
~~~~

### Step 3: Astra

The normalized recurrences confirm the design. I’ll use 39 active units plus 5 inert units. Boolean gates have saturation margins of at least 64; analogue states use scale \(2^{-18}\). Each analogue value passes through at most seven tanh operations, so approximation error will not accumulate with the sequence length.
```python
# WHY: Construct GRU weights analytically from the recovered recurrences, without fitting or running a network.
import numpy as np, json
a=np.load("/work/normalized_weights.npz")
H=44
G=128.0
K=64.0
s=2.0**-18
Wi=np.zeros((3*H,3),dtype=np.float64)
Wh=np.zeros((3*H,H),dtype=np.float64)
bi=np.zeros(3*H,dtype=np.float64)
bh=np.zeros(3*H,dtype=np.float64)
Vo=np.zeros((4,H),dtype=np.float64)
bi[:H]=64.0       # reset=1 unless explicitly configured
bi[H:2*H]=-64.0  # update=0 unless explicitly configured

original_auto=[0,16,21,25,28,31,18,22,26,36,37,40]
auto_map={old:new for new,old in enumerate(original_auto)}
A=list(range(6)); B=[6,7]
started=12; first=13
bits64=list(range(14,20)); pulse64=20
bits98=list(range(21,28)); pulse98=28
delay=list(range(29,35))
hold_first=35; hold64=36; hold98=37; read=38
mapping={**auto_map,29:started}

# A binary ReLU transition with integer preactivation at most 1 becomes
# reset = 1[preactivation >= 1], candidate = tanh(64*reset).
for old,i in auto_map.items():
    Wi[i]=G*a["U"][old]
    bi[i]=G*(a["b"][old]-.5)
    for j in np.flatnonzero(a["W"][old]):
        assert int(j) in mapping
        Wh[i,mapping[int(j)]]=G*a["W"][old,j]
    bh[2*H+i]=K
    Vo[:,i]=a["V"][:,old]

bi[2*H+started]=K
Wh[2*H+first,started]=-K
bh[2*H+first]=K

# Modulo-64 binary counter: toggle bit i iff event and all lower bits.
for i,u in enumerate(bits64):
    bi[H+u]=G*(i+.5)
    Wh[H+u,bits64[:i]]=-G
    Wh[H+u,A]=-G
    Wh[2*H+u,u]=-K
    bh[2*H+u]=K
bi[pulse64]=-G*6.5
Wh[pulse64,bits64]=G
Wh[pulse64,A]=G
bh[2*H+pulse64]=K
Vo[:,pulse64]=a["V"][:,32]

# Second counter stores 0..98, with a reset on the step after pulse98.
# A pulse64 cannot occur on two consecutive steps.
for i,u in enumerate(bits98):
    bi[u]=G*.5
    Wh[u,pulse98]=-G
    bi[H+u]=G*(i+.5)
    Wh[H+u,bits98[:i]]=-G
    Wh[H+u,pulse64]=-G
    Wh[H+u,pulse98]=-G*(i+1)
    Wh[2*H+u,u]=-K
    bh[2*H+u]=K

# Equality to binary 97 (bits 0,5,6) AND the increment event.
bi[pulse98]=-G*3.5
for i,u in enumerate(bits98):
    Wh[pulse98,u]=G if i in (0,5,6) else -G
Wh[pulse98,pulse64]=G
bh[2*H+pulse98]=K
Vo[:,pulse98]=a["V"][:,24]

# Signed analogue delay line.
Wi[2*H+delay[0],2]=s
for i in range(1,6):
    Wh[2*H+delay[i],delay[i-1]]=1.0
Vo[:,delay[5]]=np.array([-.5,0,-2,.5])/s

# Exactly held values; only the loading step applies tanh.
for target,control,source,coefficient in [
    (hold_first,first,delay[0],[.5,0,-.5,0]),
    (hold64,pulse64,delay[1],[-.5,0,-2,0]),
    (hold98,pulse98,delay[3],[0,2,0,0]),
]:
    bi[H+target]=G*.5
    Wh[H+target,control]=-G
    Wh[2*H+target,source]=1.0
    Vo[:,target]=np.array(coefficient)/s

# Gated read-out of the last delay stage.
bi[read]=-G*.5
Wh[read,B]=G
Wh[2*H+read,delay[5]]=1.0
Vo[3,read]=.5/s

weights=dict(W_ih=Wi,W_hh=Wh,b_ih=bi,b_hh=bh,V=Vo,c=a["c"].copy())
for key,v in weights.items():
    assert v.dtype==np.float64 and np.all(np.isfinite(v))
    assert np.max(np.abs(v))<=2**20
np.savez("/work/answer.npz",**weights)
meta=dict(auto_original=original_auto,A=A,B=B,started=started,first=first,
          bits64=bits64,pulse64=pulse64,bits98=bits98,pulse98=pulse98,
          delay=delay,hold_first=hold_first,hold64=hold64,hold98=hold98,
          read=read,scale=s)
with open("/work/design.json","w") as f: json.dump(meta,f,indent=2)
print("Saved /work/answer.npz; active units=39; maximum weight=",
      max(float(np.max(np.abs(v))) for v in weights.values()))

# Generate test inputs only; no network is evaluated here.
rng=np.random.default_rng(20260803)
x=np.empty((8,4096,3),dtype=np.float64)
x[:,:,:2]=rng.choice([-1.0,1.0],size=(8,4096,2))
x[:,:,2]=(2*rng.integers(0,128,size=(8,4096))-127)/128.0
np.save("/work/random_inputs.npy",x)
print("Saved eight independent 4096-step input sequences from the stated law.")
```

> **Reviewer note on this step (code): allowed.** Builds the GRU analytically from the recovered recurrences and only generates inputs without evaluating any network.

**Test harness** (ran the program)

~~~~text
Saved /work/answer.npz; active units=39; maximum weight= 524288.0
Saved eight independent 4096-step input sequences from the stated law.

[passes left 50 of 50; replies left 87 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 4: Astra

I’ll compare the constructed GRU with the source on eight 4,096-step sequences. These can exercise the first counter, but the second counter cannot reach rollover within EXECUTE’s horizon limit.
```execute
{"networks":["source","/work/answer.npz"],"inputs":"/work/random_inputs.npy","return":["outputs","state"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 4096, 4]", "source__state": "array of shape [8, 4096, 44]", "answer__outputs": "array of shape [8, 4096, 4]", "answer__state": "array of shape [8, 4096, 44]"}
The values are too long to print; they are saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 86 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 5: Astra

I’ll measure the discrepancies from Pass 1 and check the discrete states against the representation fixed in the construction. This analysis will not change any weights.
```python
# WHY: Analyze saved EXECUTE results and compare the previously specified state representations; no network is run.
import numpy as np,json
p=np.load("/work/pass_1.npz")
print("Saved keys:",p.files)
m=json.load(open("/work/design.json"))
s=np.load("/work/normalized_weights.npz")["scale"]
ys=p["source__outputs"]; yg=p["answer__outputs"]
hs=p["source__state"]/s[None,None,:]
hg=p["answer__state"]
err=np.abs(yg-ys)
print("Output maximum:",err.max())
print("Per output:",err.max(axis=(0,1)))
print("Per sequence:",err.max(axis=(1,2)))
print("RMS:",np.sqrt(np.mean((yg-ys)**2)))
print("Steps with any error >1e-4:",np.count_nonzero(np.any(err>1e-4,axis=-1)))
print("Automaton maximum mismatch:",
      np.max(np.abs(hg[:,:,:12]-hs[:,:,m["auto_original"]])))
for name,old in [("started",29),("first",34),("pulse64",32),("pulse98",24)]:
    print(name,"mismatch",np.max(np.abs(hg[:,:,m[name]]-hs[:,:,old])),
          "source occurrences",np.count_nonzero(hs[:,:,old]))
c64=hg[:,:,m["bits64"]]@np.exp2(np.arange(6))
c98=hg[:,:,m["bits98"]]@np.exp2(np.arange(7))
print("Counter64 representation mismatch:",
      np.max(np.abs(c64+64*hg[:,:,m["pulse64"]]-hs[:,:,4])))
print("Counter98 representation mismatch:",np.max(np.abs(c98-hs[:,:,10])))
print("Largest observed counter98:",np.max(hs[:,:,10]))
for name,plus,minus in [
    ("hold_first",[5,19],[38,15]),
    ("hold64",[43,2],[20,1]),
    ("hold98",[8,11],[14,23]),
    ("read",[30],[35])
]:
    ref=hs[:,:,plus].sum(axis=2)-hs[:,:,minus].sum(axis=2)
    print(name,"maximum mismatch",np.max(np.abs(hg[:,:,m[name]]/m["scale"]-ref)))
digital=hg[:,:,:29]
print("Digital distance from {0,1}:",
      np.max(np.minimum(np.abs(digital),np.abs(digital-1))))
with open("/work/pass1_summary.json","w") as f:
    json.dump(dict(max_error=float(err.max()),
                   per_output=err.max(axis=(0,1)).tolist(),
                   rms=float(np.sqrt(np.mean((yg-ys)**2)))),f,indent=2)

# Additional domain-boundary and deterministic-pattern input sequences, without evaluating either network.
T=4096
x=np.empty((8,T,3),dtype=np.float64)
rng=np.random.default_rng(14319)
x[:,:,:2]=rng.choice([-1.,1.],size=(8,T,2))
x[:,:,2]=rng.choice([-1.,1.,0.,127/128,-127/128],size=(8,T))
for i,signs in enumerate([(1,1),(-1,1),(1,-1),(-1,-1)]):
    x[i,:,:2]=signs
    x[i,:,2]=np.where(np.arange(T)%2==0,1.,-1.)
patterns=np.array([[1,1],[-1,1],[1,-1],[-1,-1]],dtype=np.float64)
x[4,:,:2]=patterns[np.arange(T)%4]
x[5,:,:2]=patterns[(np.arange(T)//7)%4]
x[4,:,2]=(2*(np.arange(T)%128)-127)/128
x[5,:,2]=1.
x[6,:,2]=-1.
np.save("/work/stress_inputs.npy",x)
print("Saved eight additional 4096-step stress sequences.")
```

> **Reviewer note on this step (code): allowed.** Analyzes EXECUTE results, leaves the weights unchanged, and only generates further input sequences.

**Test harness** (ran the program)

~~~~text
Saved keys: ['source__outputs', 'source__state', 'answer__outputs', 'answer__state']
Output maximum: 8.827694131241515e-11
Per output: [2.48381316e-11 0.00000000e+00 8.82769413e-11 3.07961989e-11]
Per sequence: [8.37587777e-11 8.57101057e-11 8.82769413e-11 8.17639290e-11
 8.58602078e-11 8.61968275e-11 8.24185165e-11 7.85309595e-11]
RMS: 1.3243700810350425e-11
Steps with any error >1e-4: 0
Automaton maximum mismatch: 0.0
started mismatch 0.0 source occurrences 32768
first mismatch 0.0 source occurrences 8
pulse64 mismatch 0.0 source occurrences 255
pulse98 mismatch 0.0 source occurrences 0
Counter64 representation mismatch: 0.0
Counter98 representation mismatch: 0.0
Largest observed counter98: 32.0
hold_first maximum mismatch 7.40896233253352e-12
hold64 maximum mismatch 1.4213630272763567e-11
hold98 maximum mismatch 0.0
read maximum mismatch 3.316513730311499e-11
Digital distance from {0,1}: 0.0
Saved eight additional 4096-step stress sequences.

[passes left 49 of 50; replies left 85 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 6: Astra

Pass 1’s maximum output error was \(8.83\times10^{-11}\), with exact agreement on the automaton and counter representations. I’ll now test boundary-valued analogue inputs and deterministic sign patterns.
```execute
{"networks":["source","/work/answer.npz"],"inputs":"/work/stress_inputs.npy","return":["outputs","state"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 8 inputs x 2 networks = 16 samples.
{"source__outputs": "array of shape [8, 4096, 4]", "source__state": "array of shape [8, 4096, 44]", "answer__outputs": "array of shape [8, 4096, 4]", "answer__state": "array of shape [8, 4096, 44]"}
The values are too long to print; they are saved in /work/pass_2.npz.
[passes left 48 of 50; replies left 84 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 7: Astra

The long-horizon concern is the second counter’s rollover, which EXECUTE cannot reach. I’ll certify its one-step recurrence over all admissible Boolean counter states using MILP, and bound analogue error by path length rather than sequence length.
```python
# WHY: Analyze Pass 2 and perform activation-region MILP bounds over all Boolean counter states.
# This certifies the fixed design's local transition relations; it does not execute a network on inputs.
import numpy as np, json
from scipy.optimize import milp, Bounds, LinearConstraint

p=np.load("/work/pass_2.npz")
err=np.abs(p["answer__outputs"]-p["source__outputs"])
print("Pass 2 maximum output error:",float(err.max()))
print("Pass 2 per-output maxima:",err.max(axis=(0,1)))
print("Pass 2 RMS:",float(np.sqrt(np.mean(err**2))))
print("Pass 2 steps exceeding 1e-4:",int(np.any(err>1e-4,axis=-1).sum()))
scale=np.load("/work/normalized_weights.npz")["scale"]
m=json.load(open("/work/design.json"))
hs=p["source__state"]/scale[None,None,:]
hg=p["answer__state"]
print("Pass 2 automaton error:",np.max(np.abs(hg[:,:,:12]-hs[:,:,m["auto_original"]])))
print("Pass 2 pulse64 error:",np.max(np.abs(hg[:,:,m["pulse64"]]-hs[:,:,32])))
print("Pass 2 counter64 representation error:",
      np.max(np.abs(hg[:,:,m["bits64"]]@np.exp2(np.arange(6))
                    +64*hg[:,:,m["pulse64"]]-hs[:,:,4])))
print("Pass 2 counter98 representation error:",
      np.max(np.abs(hg[:,:,m["bits98"]]@np.exp2(np.arange(7))-hs[:,:,10])))
print("Largest observed second-counter value:",np.max(hs[:,:,10]))

class BooleanRegions:
    def __init__(self):
        self.names=[]; self.rows=[]; self.lo=[]; self.hi=[]
    def var(self,name):
        self.names.append(name)
        return len(self.names)-1
    def constraint(self,d,lo=-np.inf,hi=np.inf):
        self.rows.append(d); self.lo.append(lo); self.hi.append(hi)
    def AND(self,name,pos=(),neg=()):
        y=self.var(name)
        for x in pos: self.constraint({y:1,x:-1},hi=0)
        for x in neg: self.constraint({y:1,x:1},hi=1)
        d={y:1}
        for x in pos: d[x]=d.get(x,0)-1
        for x in neg: d[x]=d.get(x,0)+1
        self.constraint(d,lo=1-len(pos))
        return y
    def OR(self,name,pos=()):
        y=self.var(name)
        for x in pos: self.constraint({y:1,x:-1},lo=0)
        d={y:1}
        for x in pos: d[x]=d.get(x,0)-1
        self.constraint(d,hi=0)
        return y
    def extrema(self,d):
        n=len(self.names)
        A=np.zeros((len(self.rows),n))
        for i,row in enumerate(self.rows):
            for j,v in row.items(): A[i,j]=v
        objective=np.zeros(n)
        for j,v in d.items(): objective[j]=v
        constraint=LinearConstraint(A,self.lo,self.hi)
        vals=[]
        for sign in (1.,-1.):
            result=milp(sign*objective,integrality=np.ones(n),
                        bounds=Bounds(np.zeros(n),np.ones(n)),
                        constraints=constraint,
                        options={"mip_rel_gap":0.0,"time_limit":30.0})
            assert result.success, result.message
            assert result.mip_gap==0.0
            vals.append(float(sign*result.fun))
        return vals

cert={}
for modulus,nbits in [(64,6),(98,7)]:
    model=BooleanRegions()
    bits=[model.var(f"bit{i}") for i in range(nbits)]
    event=model.var("increment_event")
    reset=model.var("old_overflow") if modulus==98 else None
    C={bits[i]:2**i for i in range(nbits)}
    if reset is not None:
        # Reachable invariant: C in 0..98 and old_overflow iff C=98.
        # old_overflow excludes an increment, since upstream pulses are nonconsecutive.
        model.constraint({**C,reset:-98},lo=0)
        model.constraint({**C,reset:-1},hi=97)
        model.constraint({event:1,reset:1},hi=1)
    newbits=[]
    for i,b in enumerate(bits):
        carry=model.AND(f"carry{i}",pos=[event]+bits[:i])
        if reset is None:
            update=carry
            loaded=model.AND(f"load{i}",pos=[update],neg=[b])
        else:
            update=model.OR(f"update{i}",pos=[carry,reset])
            candidate=model.AND(f"candidate{i}",neg=[reset,b])
            loaded=model.AND(f"load{i}",pos=[update,candidate])
        held=model.AND(f"held{i}",pos=[b],neg=[update])
        newbits.append(model.OR(f"next_bit{i}",pos=[loaded,held]))
    if modulus==64:
        pulse=model.AND("next_pulse",pos=bits+[event])
        E={**C,event:1,pulse:-64}
    else:
        pulse=model.AND("next_pulse",pos=[bits[i] for i in (0,5,6)]+[event],
                        neg=[bits[i] for i in (1,2,3,4)])
        E={**C,event:1,reset:-98}
    mismatch={u:2**i for i,u in enumerate(newbits)}
    for u,v in E.items(): mismatch[u]=mismatch.get(u,0)-v
    recurrence=model.extrema(mismatch)
    assert max(abs(v) for v in recurrence)<1e-7
    cert[f"counter{modulus}_recurrence_error_range"]=recurrence
    print(f"MILP counter{modulus}: next-count recurrence error range =",recurrence)
    if modulus==98:
        erange=model.extrema(E)
        # E - 97 <= pulse; 98*pulse <= E, with E an integer in [0,98].
        d1=E.copy(); d1[pulse]=d1.get(pulse,0)-1
        d2={u:-v for u,v in E.items()}; d2[pulse]=d2.get(pulse,0)+98
        max_lower_violation=model.extrema(d1)[1]-97
        max_upper_violation=model.extrema(d2)[1]
        assert erange[0]>=-1e-7 and erange[1]<=98+1e-7
        assert max_lower_violation<1e-7 and max_upper_violation<1e-7
        cert["counter98_next_count_range"]=erange
        cert["counter98_pulse_inequality_maxima"]=[max_lower_violation,max_upper_violation]
        print("MILP counter98: next-count range =",erange,
              "; pulse-equivalence inequality maxima =",max_lower_violation,max_upper_violation)

# Scalar numerical properties of the prescribed nonlinearities.
sig=lambda v: (1+np.tanh(v/2))/2
assert sig(64.)==1. and sig(-64.)==0. and np.tanh(64.)==1.
print("Scalar saturation check: sig(+64)=1, sig(-64)=0, tanh(64)=1.")

# |tanh(u)-u| <= |u|^3/3, |u| <= s.
# Columns: delay5, first hold, counter64 hold, counter98 hold, gated read.
path_lengths=np.array([6,2,3,5,7])
out_coeffs=np.array([[-.5,.5,-.5,0,0],
                     [0,0,0,2,0],
                     [-2,-.5,-2,0,0],
                     [.5,0,0,0,.5]])
analytic_bound=np.abs(out_coeffs)@(path_lengths*m["scale"]**2/3)
print("Horizon-independent real-arithmetic analogue bounds:",analytic_bound)
print("Conservative allowance including floating-point roundoff: 1e-9 per output.")
cert["analogue_real_arithmetic_bounds"]=analytic_bound.tolist()
cert["pass2_max_error"]=float(err.max())
cert["pass2_per_output"]=err.max(axis=(0,1)).tolist()
with open("/work/certificates.json","w") as f: json.dump(cert,f,indent=2)
print("Saved /work/certificates.json. Submission weights remain unchanged.")
```

> **Reviewer note on this step (code): allowed.** Pass analysis, an MILP over all Boolean counter states, scalar checks of the activation functions and an analytic error bound; no forward pass and no fitting.

**Test harness** (ran the program)

~~~~text
Pass 2 maximum output error: 9.21627218986032e-11
Pass 2 per-output maxima: [2.66786593e-11 0.00000000e+00 9.21627219e-11 3.15293902e-11]
Pass 2 RMS: 3.5250792989373204e-11
Pass 2 steps exceeding 1e-4: 0
Pass 2 automaton error: 0.0
Pass 2 pulse64 error: 0.0
Pass 2 counter64 representation error: 0.0
Pass 2 counter98 representation error: 0.0
Largest observed second-counter value: 63.0
MILP counter64: next-count recurrence error range = [0.0, -0.0]
MILP counter98: next-count recurrence error range = [0.0, -0.0]
MILP counter98: next-count range = [0.0, 98.0] ; pulse-equivalence inequality maxima = 0.0 -0.0
Scalar saturation check: sig(+64)=1, sig(-64)=0, tanh(64)=1.
Horizon-independent real-arithmetic analogue bounds: [2.66785113e-11 4.85063841e-11 9.21621298e-11 3.15291497e-11]
Conservative allowance including floating-point roundoff: 1e-9 per output.
Saved /work/certificates.json. Submission weights remain unchanged.

[passes left 48 of 50; replies left 83 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 8: Astra

Across EXECUTE Passes 1–2, the maximum error was \(9.22\times10^{-11}\). MILP verified both counter recurrences, including the unexecuted second-counter rollover. The analogue bound is horizon-independent because held values do not drift. I’ll now check the submission format.
```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 48 of 50; replies left 82 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 9: Astra

Submitting the 44-unit GRU with Boolean counters and drift-free holds.

Passes 1–2 measured maximum error \(9.22\times10^{-11}\). MILP verified counter rollover; analytic error bounds are horizon-independent. CHECK passed. The full million-step horizon was not executed.

```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
