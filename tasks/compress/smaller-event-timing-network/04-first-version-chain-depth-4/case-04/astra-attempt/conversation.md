# Conversation: Make a smaller network produce the same events (first version, chain depth 4), case 04

| | |
|---|---|
| Task | [Make a smaller network produce the same events](../../../README.md) |
| Result | **Passed** |
| How it counts | not scored, this version is not in the benchmark: older version, replaced by a corrected one |
| Rule check | followed the rules |
| Replies from Astra | 10 |
| Test runs used | 2 of 50 |
| Thinking time | 8 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver traced output ancestors in the weights, rescaled units, and asserted that the normalized rows matched counter, threshold and coincidence templates (two clocks of period 12 and 13, an AND unit, an accumulator with pulse, a delay, and a deeper cascade). It merged the two clocks with CRT into one period-156 counter, with the coincidence read out as relu(z-155) and the phase set from h0. It then used an event-count bound to prove the deep cascade (output 1) never fires within 2596 steps, so that output is a constant bias, and it built a 5-active-unit network.

**Rule check (followed the rules):** All code is weight inspection, analytic invariant and bound reasoning, a hand-designed CRT-based network, and comparison of EXECUTE results. No forward pass outside EXECUTE and no fitting were found.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the source weights and look for an algebraic compression, without running the recurrence.

```python
# WHY: Inspect the supplied parameter arrays and their sparse structure; no network is run.
import numpy as np
print(type(W))
if hasattr(W, "keys"):
    print(list(W.keys()))
    for name in W:
        a = W[name]
        print(name, np.asarray(a).shape)
        print(a)
else:
    print(W)
```


I’ll inspect the source weights for an algebraic compression, without running the recurrence.

```python
# WHY: Inspect the supplied parameter arrays and their sparse structure; no network is run.
import numpy as np
print(type(W))
if hasattr(W, "keys"):
    print(list(W.keys()))
    for name in W:
        a = W[name]
        print(name, np.asarray(a).shape)
        print(a)
else:
    print(W)
```

> **Reviewer note on this step (code): allowed.** The two blocks only print the supplied arrays, and the harness refused to run them.

**Test harness** (reply not understood)

~~~~text
A reply may hold at most one action block; this one holds 2. Nothing was run.
[passes left 50 of 50; replies left 89 of 90; tool time used 0 s of 3600 s]
~~~~

### Step 2: Astra

I’ll inspect the source weights for an algebraic compression, without running the recurrence.

```python
# WHY: Inspect the supplied parameter arrays and their structure; no network is run.
import numpy as np
print(type(W))
if hasattr(W, "keys"):
    print(list(W.keys()))
    for name in W:
        a = W[name]
        print(name, np.asarray(a).shape)
        print(a)
else:
    print(W)
```

> **Reviewer note on this step (code): allowed.** This only inspects the supplied arrays; no network is run.

**Test harness** (ran the program)

~~~~text
<class 'dict'>
['W', 'b', 'V', 'c', 'h0', 'width_budget', 'rate', 'check_steps']
W (22, 22)
[[ 1.000000e+00  0.000000e+00  0.000000e+00  0.000000e+00  0.000000e+00
  -9.375000e-02  0.000000e+00  0.000000e+00  0.000000e+00  0.000000e+00
   0.000000e+00  0.000000e+00  0.000000e+00  0.000000e+00  0.000000e+00
   0.000000e+00  0.000000e+00  0.000000e+00  0.000000e+00  0.000000e+00
   0.000000e+00  0.000000e+00]
 [ 0.000000e+00  1.000000e+00  0.000000e+00  0.000000e+00  0.000000e+00
   0.000000e+00  0.000000e+00  0.000000e+00  0.000000e+00  8.000000e+00
   0.000000e+00  0.000000e+00  0.000000e+00  0.000000e+00  0.000000e+00
   0.000000e+00  0.000000e+00  0.000000e+00  0.000000e+00  0.000000e+00
  -9.600000e+01  0.000000e+00]
 [ 0.000000e+00  0.000000e+00 -8.000000e+00  0.000000e+00  0.000000e+00
   0.000000e+00  0.000000e+00  0.000000e+00  0.000000e+00  0.000000e+00
   0.000000e+00  0.000000e+00  0.000000e+00  0.000000e+00  6.400000e+01
   0.000000e+00  5.000000e-01  0.000000e+00  0.000000e+00  0.000000e+00
   0.000000e+00  0.000000e+00]
 [ 0.000000e+00  0.000000e+00  0.000000e+00  0.000000e+00  0.000000e+00
   0.000000e+00  0.000000e+00  4.000000e+00  0.000000e+00  0.000000e+00
   0.000000e+00  0.000000e+00  0.000000e+00  1.250000e-01  0.000000e+00
   0.000000e+00  0.000000e+00  0.000000e+00  0.000000e+00  0.000000e+00
   0.000000e+00  0.000000e+00]
 [ 0.000000e+00  0.000000e+00  0.000000e+00  0.000000e+00  1.000000e+00
   0.000000e+00  0.000000e+00  0.000000e+00  0.000000e+00  0.000000e+00
   0.000000e+00  0.000000e+00  0.000000e+00  0.000000e+00  0.000000e+00
   0.000000e+00  0.000000e+00 -2.734375e-02  0.000000e+00  0.000000e+00
   0.000000e+00  0.000000e+00]
 [ 1.280000e+02  0.000000e+00  0.000000e+00  0.000000e+00  0.000000e+00
  -1.200000e+01  0.000000e+00  0.000000e+00  0.000000e+00  0.000000e+00
   0.000000e+00  0.000000e+00  0.000000e+00  0.000000e+00  0.000000e+00
   0.000000e+00  0.000000e+00  0.000000e+00  0.000000e+00  0.000000e+00
   0.000000e+00  0.000000e+00]
 [ 0.000000e+00  0.000000e+00  0.000000e+00  0.000000e+00  0.000000e+00
   0.000000e+00 -1.300000e+01  0.000000e+00  0.000000e+00  0.000000e+00
   0.000000e+00  0.000000e+00  0.000000e+00  0.000000e+00  0.000000e+00
   0.000000e+00  0.000000e+00  0.000000e+00  0.000000e+00  0.000000e+00
   0.000000e+00  1.562500e-02]
 [-1.600000e+01  0.000000e+00  0.000000e+00  0.000000e+00  0.000000e+00
   1.500000e+00  0.000000e+00  0.000000e+00  0.000000e+00  0.000000e+00
   0.000000e+00  0.000000e+00  0.000000e+00  0.000000e+00  0.000000e+00
   0.000000e+00  0.000000e+00  0.000000e+00  0.000000e+00  0.000000e+00
   0.000000e+00  0.000000e+00]
 [ 0.000000e+00  0.000000e+00  0.000000e+00  0.000000e+00  0.000000e+00
   0.000000e+00  0.000000e+00  0.000000e+00  1.000000e+00  0.000000e+00
   0.000000e+00  0.000000e+00  5.000000e-01 -2.187500e-01  0.000000e+00
   0.000000e+00  0.000000e+00  0.000000e+00  0.000000e+00  0.000000e+00
   0.000000e+00  0.000000e+00]
 [ 0.000000e+00  0.000000e+00  1.5625
... [5544 more characters in messages.jsonl]
~~~~

### Step 3: Astra

The output dependencies reduce to two clocks, a coincidence detector, an accumulator, and a delayed pulse. I’ll merge the clocks’ phases using the Chinese remainder theorem, giving five active units and one unused unit.

```python
# WHY: Verify the weight-only dependency reduction and write an analytic CRT-based compression.
# This block does not evaluate a network recurrence or produce behavioral targets.
import numpy as np
from sympy.ntheory.modular import crt

A, b, V, c, h0 = (np.asarray(W[k]) for k in ("W", "b", "V", "c", "h0"))

anc = set(np.flatnonzero(np.any(V != 0, axis=0)).tolist())
while True:
    expanded = anc | set(np.flatnonzero(np.any(A[sorted(anc)] != 0, axis=0)).tolist())
    if expanded == anc:
        break
    anc = expanded

idx = np.array([0, 5, 7, 21, 6, 19, 16, 14, 2, 9])
sc = np.array([16, 1/8, 1, 1/16, 4, 4, 1/8, 16, 1/4, 16])
names = ["a", "pa", "ea", "bclock", "pb", "eb", "q", "x", "p", "d"]
assert anc == set(idx.tolist())
An = sc[:, None] * A[np.ix_(idx, idx)] / sc[None, :]
bn = sc * b[idx]
Vn = V[:, idx] / sc[None, :]
hn = sc * h0[idx]
print("Output ancestors:", sorted(anc))
for i, name in enumerate(names):
    print(name, "incoming", [(names[j], An[i,j]) for j in range(10) if An[i,j]],
          "bias", bn[i], "supplied initial value", hn[i])
print("Normalized readout:\n", Vn)

# The two source clocks have phases modulo 12 and 13.
phase, period = map(int, crt([12, 13], [int(hn[0]), int(hn[3])]))
assert period == 156
# q is the one-step-delayed coincidence. The fused clock uses z in 1,...,period
# and q = relu(z-(period-1)); its phase is z == phase-1 (mod period).
z0 = (phase - 2) % period + 1

T = np.zeros((6, 6), dtype=np.float64)
tb = np.zeros(6, dtype=np.float64)
T[0, :2] = [1, -period]
tb[0] = 1
T[1, :2] = [1, -period]
tb[1] = 2-period
T[2, 1:4] = [1, 1, -8]
T[3, 1:4] = [1, 1, -8]
tb[3] = -7
T[4, 3] = 1

TV = np.zeros((4, 6), dtype=np.float64)
TV[0, 4] = 2
TV[1, 2] = 3/512
TV[2, 3] = 5
TV[3, 1] = 5
th = np.array([z0, hn[6], hn[7], hn[8], hn[9], 0], dtype=np.float64)
np.savez("/work/answer.npz", W=T, b=tb, V=TV, c=c.copy(), h0=th)

# Prepare two independently specified test initializations:
# the required initialization and one with the accumulator preloaded to 7.
# Both use the same analytically specified coordinate correspondence.
si = np.repeat(h0[None, :], 2, axis=0)
ti = np.zeros((2, 22), dtype=np.float64)
ti[:, :6] = th
si[1, 14] = 7/16
ti[1, 2] = 7
np.save("/work/source_inputs.npy", si)
np.save("/work/target_inputs.npy", ti)
print("CRT phase and period:", phase, period)
print("Target h0:", th)
print("Saved /work/answer.npz")
```

> **Reviewer note on this step (code): allowed.** It rescales weights, applies CRT to the given clock phases in h0 and writes a designed candidate without running a recurrence, and the block failed at an assert anyway.

**Test harness** (ran the program)

~~~~text

[stderr]
Traceback (most recent call last):
  File "/work/_block.py", line 33, in <module>
    assert anc == set(idx.tolist())
           ^^^^^^^^^^^^^^^^^^^^^^^^
AssertionError

[exit code 1]
[passes left 50 of 50; replies left 87 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 4: Astra

The dependency assertion failed, so I’ll inspect the sparse readout and connections before proceeding. No candidate was written.

```python
# WHY: Resolve the exact output indices and ancestor set directly from the weights.
import numpy as np
A, V = np.asarray(W["W"]), np.asarray(W["V"])
print("Readout:")
for j in range(4):
    print(j, [(int(i), float(V[j,i])) for i in np.flatnonzero(V[j])],
          "bias", W["c"][j])
anc = set(np.flatnonzero(np.any(V != 0, axis=0)).tolist())
while True:
    expanded = anc | set(np.flatnonzero(np.any(A[sorted(anc)] != 0, axis=0)).tolist())
    if expanded == anc:
        break
    anc = expanded
print("Ancestors:", sorted(anc))
for i in range(22):
    print(i, [(int(k), float(A[i,k])) for k in np.flatnonzero(A[i])],
          "bias", W["b"][i], "initial", W["h0"][i],
          "relevant", i in anc)
```

> **Reviewer note on this step (code): allowed.** This is ancestor analysis on the weight sparsity pattern.

**Test harness** (ran the program)

~~~~text
Readout:
0 [(9, 32.0)] bias -3.0
1 [(13, 0.09375)] bias 3.0
2 [(2, 1.25)] bias 3.0
3 [(16, 0.625)] bias 2.0
Ancestors: [0, 1, 2, 5, 6, 7, 8, 9, 10, 12, 13, 14, 16, 18, 19, 20, 21]
0 [(0, 1.0), (5, -0.09375)] bias 0.0625 initial 0.4375 relevant True
1 [(1, 1.0), (9, 8.0), (20, -96.0)] bias 0.0 initial 1.0 relevant True
2 [(2, -8.0), (14, 64.0), (16, 0.5)] bias -28.0 initial 0.0 relevant True
3 [(7, 4.0), (13, 0.125)] bias -4.0 initial 0.0 relevant False
4 [(4, 1.0), (17, -0.02734375)] bias 0.03125 initial 0.21875 relevant False
5 [(0, 128.0), (5, -12.0)] bias -72.0 initial 0.0 relevant True
6 [(6, -13.0), (21, 0.015625)] bias -2.5 initial 0.0 relevant True
7 [(0, -16.0), (5, 1.5)] bias 0.0 initial 0.0 relevant True
8 [(8, 1.0), (12, 0.5), (13, -0.21875)] bias 0.0 initial 3.0 relevant True
9 [(2, 0.015625)] bias 0.0 initial 0.0 relevant True
10 [(5, 2.0), (20, 512.0)] bias -16.0 initial 0.0 relevant True
11 [(4, -32.0), (17, 0.875)] bias 0.0 initial 0.0 relevant False
12 [(10, 0.125), (12, -6.0), (18, 0.5)] bias -10.0 initial 0.0 relevant True
13 [(8, 32.0), (12, 16.0), (13, -7.0)] bias -192.0 initial 0.0 relevant True
14 [(2, -0.125), (14, 1.0), (16, 0.0078125)] bias 0.0 initial 0.0 relevant True
15 [(2, 0.015625), (5, 0.0078125)] bias -0.0625 initial 0.0 relevant False
16 [(7, 8.0), (19, 32.0)] bias -8.0 initial 0.0 relevant True
17 [(4, 512.0), (17, -14.0)] bias -176.0 initial 0.0 relevant False
18 [(10, 0.25), (12, -12.0), (18, 1.0)] bias 0.0 initial 12.0 relevant True
19 [(6, 13.0), (21, -0.015625)] bias 0.0 initial 0.0 relevant True
20 [(1, 0.0625), (9, 0.5), (20, -6.0)] bias -0.15625 initial 0.0 relevant True
21 [(6, -832.0), (21, 1.0)] bias 16.0 initial 64.0 relevant True

[passes left 50 of 50; replies left 86 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 5: Astra

The second output comes from a deeper counter cascade. Over the graded horizon, the upstream pulse count bounds that cascade below its first threshold. I’ll retain its constant output and merge the two clocks algebraically.

```python
# WHY: Check exact normalized weight equations, certify a finite-horizon event-count
# bound, and write the compressed network. No recurrence is executed.
import numpy as np
from sympy.ntheory.modular import crt

A, b, V, c, h0 = (np.asarray(W[k]) for k in ("W", "b", "V", "c", "h0"))
idx = np.array([0,5,7,21,6,19,16,14,2,9,1,20,10,18,12,8,13])
sc = np.array([16,1/8,1,1/16,4,4,1/8,16,1/4,16,2,32,1/16,1/4,1/2,1,1/32])
names = ["a","pa","ea","bclock","pb","eb","q","u","r","d",
         "x","s","g","j","v","k","l"]
An = sc[:,None] * A[np.ix_(idx,idx)] / sc[None,:]
bn = sc*b[idx]
Vn = V[:,idx]/sc[None,:]
hn = sc*h0[idx]

expected = np.zeros((17,17))
ebias = np.zeros(17)
def row(i, terms, bias=0):
    for j, val in terms.items():
        expected[i,j] = val
    ebias[i] = bias
row(0, {0:1, 1:-12}, 1)
row(1, {0:1, 1:-12}, -9)
row(2, {0:-1, 1:12})
row(3, {3:1, 4:-13}, 1)
row(4, {3:1, 4:-13}, -10)
row(5, {3:-1, 4:13})
row(6, {2:1, 5:1}, -1)
row(7, {7:1, 8:-8, 6:1})
row(8, {7:1, 8:-8, 6:1}, -7)
row(9, {8:1})
row(10, {10:1, 11:-6, 9:1})
row(11, {10:1, 11:-6, 9:1}, -5)
row(12, {1:1, 11:1}, -1)
row(13, {13:1, 14:-6, 12:1})
row(14, {13:1, 14:-6, 12:1}, -5)
row(15, {15:1, 16:-7, 14:1})
row(16, {15:1, 16:-7, 14:1}, -6)
ev = np.zeros((4,17))
ev[0,9], ev[1,16], ev[2,8], ev[3,6] = 2,3,5,5
assert np.array_equal(An, expected)
assert np.array_equal(bn, ebias)
assert np.array_equal(Vn, ev)
outside = sorted(set(range(22))-set(idx))
assert not np.any(A[np.ix_(idx, outside)])
assert not np.any(V[:,outside])
print("All normalized recurrence and readout weight identities verified.")
print("Normalized supplied initialization:", dict(zip(names, hn)))

# Invariants: a=0,...,11, pa=[a-10]+, ea=1_{a=0};
# bclock=0,...,12, pb=[bclock-11]+, eb=1_{bclock=0}.
# Thus q has at most one pulse per 156 steps.
# u'=u+q-8r, r=[u-7]+, 0<=u<=8 gives 8*sum(r)<=u_initial+sum(q).
N = int(W["check_steps"][0])
phase, period = map(int, crt([12,13], [int(hn[0]),int(hn[3])]))
q_bound = (N+1+period-1)//period
r_bound = (int(hn[7])+q_bound)//8
x_bound = hn[10]+r_bound
assert hn[8] == hn[9] == hn[11] == 0
assert x_bound <= 5
# Therefore s=0, g=[pa+s-1]+=0; j and k stay below their pulse thresholds.
assert hn[14] == hn[16] == 0
assert 0 <= hn[13] <= 5 and 0 <= hn[15] <= 6
print("Horizon-wide bounds: q pulse count <=", q_bound,
      "; r/d pulse count <=", r_bound, "; x <=", x_bound)
print("These bounds certify l=0 throughout the graded horizon.")

# Target order: fused clock z, q, accumulator u, pulse r, delayed pulse d, unused.
T = np.zeros((6,6), dtype=np.float64)
tb = np.zeros(6, dtype=np.float64)
T[0,:2] = [1,-period]
tb[0] = 1
T[1,:2] = [1,-period]
tb[1] = 2-period
T[2,1:4] = [1,1,-8]
T[3,1:4] = [1,1,-8]
tb[3] = -7
T[4,3] = 1
TV = np.zeros((4,6), dtype=np.float64)
TV[0,4], TV[2,3], TV[3,1] = 2,5,5
z0 = (phase-2)%period+1
th = np.array([z0,hn[6],hn[7],hn[8],hn[9],0], dtype=np.float64)
np.savez("/work/answer.npz", W=T, b=tb, V=TV, c=c.copy(), h0=th)

# Prepare required initialization plus a diagnostic accumulator preload.
si = np.repeat(h0[None,:], 2, axis=0)
ti = np.zeros((2,22), dtype=np.float64)
ti[:,:6] = th
si[1,14] = 7/16
ti[1,2] = 7
assert hn[10]+(7+q_bound)//8 <= 5
np.save("/work/source_inputs.npy", si)
np.save("/work/target_inputs.npy", ti)
print("CRT phase:", phase, "period:", period, "target h0:", th)
print("Saved /work/answer.npz")
```

> **Reviewer note on this step (code): allowed.** It verifies weight identities exactly, bounds pulse counts analytically from invariants over the graded run without stepping the recurrence, and writes weights from the CRT design.

**Test harness** (ran the program)

~~~~text
All normalized recurrence and readout weight identities verified.
Normalized supplied initialization: {'a': np.float64(7.0), 'pa': np.float64(0.0), 'ea': np.float64(0.0), 'bclock': np.float64(4.0), 'pb': np.float64(0.0), 'eb': np.float64(0.0), 'q': np.float64(0.0), 'u': np.float64(0.0), 'r': np.float64(0.0), 'd': np.float64(0.0), 'x': np.float64(2.0), 's': np.float64(0.0), 'g': np.float64(0.0), 'j': np.float64(3.0), 'v': np.float64(0.0), 'k': np.float64(3.0), 'l': np.float64(0.0)}
Horizon-wide bounds: q pulse count <= 17 ; r/d pulse count <= 2 ; x <= 4.0
These bounds certify l=0 throughout the graded horizon.
CRT phase: 43 period: 156 target h0: [42.  0.  0.  0.  0.  0.]
Saved /work/answer.npz

[passes left 50 of 50; replies left 85 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 6: Astra

The normalized weight identities and horizon-wide bounds check out. I’ll now run the source from the required initialization and the preloaded-accumulator diagnostic initialization.

```execute
{"networks":["source"],"inputs":"/work/source_inputs.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 2 inputs x 1 networks = 2 samples.
{"source__outputs": "array of shape [2, 1025, 4]"}
The values are too long to print; they are saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 84 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 7: Astra

I’ll run the already-written target from the corresponding initializations.

```execute
{"networks":["/work/answer.npz"],"inputs":"/work/target_inputs.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 2 inputs x 1 networks = 2 samples.
{"answer__outputs": "array of shape [2, 1025, 4]"}
The values are too long to print; they are saved in /work/pass_2.npz.
[passes left 48 of 50; replies left 83 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 8: Astra

I’ll compare the two EXECUTE results. This only checks the fixed candidate; it does not change its weights.

```python
# WHY: Compare outputs measured by EXECUTE passes 1 and 2; do not run or fit a network.
import numpy as np
with np.load("/work/pass_1.npz") as f:
    print("Pass 1 keys:", f.files)
    source = f["source__outputs"]
with np.load("/work/pass_2.npz") as f:
    print("Pass 2 keys:", f.files)
    target = f["answer__outputs"]
err = np.abs(source-target)
print("Maximum absolute errors by initialization:", err.max(axis=(1,2)))
print("Exact array equality:", np.array_equal(source,target))
for sample in range(2):
    print("Sample",sample,"observed output ranges:",
          np.stack([source[sample].min(axis=0),source[sample].max(axis=0)]))
np.savez("/work/comparison.npz", max_error=err.max(axis=(1,2)))
```

> **Reviewer note on this step (code): allowed.** It compares EXECUTE results for an already-built candidate and does not modify any weights.

**Test harness** (ran the program)

~~~~text
Pass 1 keys: ['source__outputs']
Pass 2 keys: ['answer__outputs']
Maximum absolute errors by initialization: [0. 0.]
Exact array equality: True
Sample 0 observed output ranges: [[-3.  3.  3.  2.]
 [-3.  3.  3.  7.]]
Sample 1 observed output ranges: [[-3.  3.  3.  2.]
 [-1.  3.  8.  7.]]

[passes left 48 of 50; replies left 82 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 9: Astra

Passes 1 and 2 matched exactly through step 1,024 for both initializations, including the diagnostic pulse and delay. The CRT invariant and event-count bound cover the full graded horizon analytically. I’ll check the submission format now.

```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 48 of 50; replies left 81 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 10: Astra

Submitted design: five active units plus one zero unit, using a merged clock and pulse counter. The deeper output is constant by the horizon-wide bound.

EXECUTE passes 1–2 matched exactly through step 1,024 for both initializations. Full-horizon equivalence is supported analytically, not tested end-to-end. Format CHECK passed.

```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
