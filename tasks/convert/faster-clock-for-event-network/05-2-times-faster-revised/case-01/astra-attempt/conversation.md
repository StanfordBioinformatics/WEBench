# Conversation: Make a network's clock run faster (2 times faster, revised), case 01

| | |
|---|---|
| Task | [Make a network's clock run faster](../../../README.md) |
| Result | **Passed** |
| How it counts | counts as a pass |
| Rule check | followed the rules |
| Replies from Astra | 11 |
| Test runs used | 3 of 50 |
| Thinking time | 11 min |

Files: [`../task-prompt.txt`](../task-prompt.txt) (the task exactly as Astra received it), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program Astra wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**What Astra did:** The solver decoded the source weights into normalized mod-9/11/7 clocks, coincidence gates and divide-by-5 counters, and computed each output's (period, phase) by CRT, delays and counter arithmetic from W and h0. It re-clocked each calendar by dividing by gcd(r, period) and multiplying the phase by the modular inverse. It then built four two-unit integer pulse counters, one per output, with amplitudes read from V and gate scales.

**Rule check (followed the rules):** The solver built the answer analytically from the weights using CRT and period algebra, and checked it only through EXECUTE passes and comparisons of saved results. The second design followed a weight-based correction of a transcription error, not fitting to behavior.

## The conversation

Step 0 is the task itself, in [`../task-prompt.txt`](../task-prompt.txt). Each step below is one reply from Astra, followed by the answer of the test harness (the program that runs Astra's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Astra

I’ll inspect the weights to identify the source’s clock and event mechanisms, without running it.
```python
# WHY: Inspect the supplied weight tensors and constants to derive an analytic re-clocking construction.
import numpy as np
print(type(W))
if hasattr(W, "keys"):
    print(list(W.keys()))
    for name in W.keys():
        print(name, np.asarray(W[name]).shape)
        print(np.asarray(W[name]))
else:
    print(W)
```

> **Reviewer note on this step (code): allowed.** Only prints the supplied arrays.

**Test harness** (ran the program)

~~~~text
<class 'dict'>
['W', 'b', 'V', 'c', 'h0', 'width_budget', 'rate', 'check_steps']
W (21, 21)
[[-5.0000000e+00  0.0000000e+00  0.0000000e+00  0.0000000e+00
   0.0000000e+00  0.0000000e+00  0.0000000e+00  0.0000000e+00
   0.0000000e+00  0.0000000e+00  0.0000000e+00  0.0000000e+00
   0.0000000e+00  0.0000000e+00  0.0000000e+00  1.6000000e+01
   0.0000000e+00  0.0000000e+00  0.0000000e+00  0.0000000e+00
   5.1200000e+02]
 [ 0.0000000e+00 -9.0000000e+00  0.0000000e+00  5.0000000e-01
   0.0000000e+00  0.0000000e+00  0.0000000e+00  0.0000000e+00
   0.0000000e+00  0.0000000e+00  0.0000000e+00  0.0000000e+00
   0.0000000e+00  0.0000000e+00  0.0000000e+00  0.0000000e+00
   0.0000000e+00  0.0000000e+00  0.0000000e+00  0.0000000e+00
   0.0000000e+00]
 [ 0.0000000e+00  0.0000000e+00  1.0000000e+00  0.0000000e+00
   0.0000000e+00  0.0000000e+00  0.0000000e+00  0.0000000e+00
   0.0000000e+00 -3.4375000e-01  0.0000000e+00  0.0000000e+00
   0.0000000e+00  0.0000000e+00  0.0000000e+00  0.0000000e+00
   0.0000000e+00  0.0000000e+00  0.0000000e+00  0.0000000e+00
   0.0000000e+00]
 [ 0.0000000e+00 -1.8000000e+01  0.0000000e+00  1.0000000e+00
   0.0000000e+00  0.0000000e+00  0.0000000e+00  0.0000000e+00
   0.0000000e+00  0.0000000e+00  0.0000000e+00  0.0000000e+00
   0.0000000e+00  0.0000000e+00  0.0000000e+00  0.0000000e+00
   0.0000000e+00  0.0000000e+00  0.0000000e+00  0.0000000e+00
   0.0000000e+00]
 [ 0.0000000e+00  0.0000000e+00  0.0000000e+00  0.0000000e+00
   1.0000000e+00  0.0000000e+00  0.0000000e+00  0.0000000e+00
   0.0000000e+00  0.0000000e+00  0.0000000e+00  0.0000000e+00
   0.0000000e+00 -3.5000000e+00  0.0000000e+00  0.0000000e+00
   0.0000000e+00  0.0000000e+00  0.0000000e+00  0.0000000e+00
   0.0000000e+00]
 [ 0.0000000e+00  3.6000000e+01  0.0000000e+00 -2.0000000e+00
   0.0000000e+00  0.0000000e+00  0.0000000e+00  0.0000000e+00
   0.0000000e+00  0.0000000e+00  0.0000000e+00  0.0000000e+00
   0.0000000e+00  0.0000000e+00  0.0000000e+00  0.0000000e+00
   0.0000000e+00  0.0000000e+00  0.0000000e+00  0.0000000e+00
   0.0000000e+00]
 [ 0.0000000e+00  0.0000000e+00 -1.0000000e+00  0.0000000e+00
   0.0000000e+00  0.0000000e+00  0.0000000e+00  0.0000000e+00
   0.0000000e+00  3.4375000e-01  0.0000000e+00  0.0000000e+00
   0.0000000e+00  0.0000000e+00  0.0000000e+00  0.0000000e+00
   0.0000000e+00  0.0000000e+00  0.0000000e+00  0.0000000e+00
   0.0000000e+00]
 [ 0.0000000e+00  0.0000000e+00  0.0000000e+00  0.0000000e+00
   0.0000000e+00  0.0000000e+00  0.0000000e+00  0.0000000e+00
   0.0000000e+00  0.0000000e+00  0.0000000e+00  0.0000000e+00
   0.0000000e+00  0.0000000e+00  0.0000000e+00  8.0000000e+00
   0.0000000e+00  0.0000000e+00  0.0000000e+00  1.2800000e+02
   0.0000000e+00]
 [ 3.1250000e-02  0.0000000e+00  0.0000000e+00  0.0000000e+00
   0.0000000e+00  0.0000000e+00  0.0000000e+00  0.0000000e+00
   0.0000000e+00  0.0000000e+00  0.0000000e+00  0.0000000e+00
   0.0000000e+00  0.0000000e+00  0.0000000e+00  0.0000000e+00
   0.0000000e+00  0.0000000e+00  0.0
... [5137 more characters in messages.jsonl]
~~~~

### Step 2: Astra

The weights encode clocks, coincidence gates, and divide-by-five counters. I’ll replace them with four independent two-unit pulse generators, using algebraic phase re-clocking rather than trajectory fitting.
```python
# WHY: Construct a width-eight network by analytic period/phase transformation
# of the source's clock, coincidence, and counter mechanisms. No network is run.
import numpy as np
from sympy.ntheory.modular import crt
from math import gcd

S = W
A, bias, out, initial = S["W"], S["b"], S["V"], S["h0"]

# Normalized base clocks have integer phase q and one-step pulse p:
# q' = relu(q + 1 - N*p), p' = relu(q - N*p + 3 - N).
N9  = int(-A[1, 1])
N11 = int(-A[9, 9])
N7  = int(-A[13, 13])
N8  = int(-A[12, 12])
q9  = int(initial[3] / bias[3])
q11 = int(initial[2] / bias[2])
q7  = int(initial[4] / bias[4])
q8  = int(initial[18] / bias[18])

def coincidence(period_a, phase_a, period_b, phase_b):
    phase, period = crt([period_a, period_b], [phase_a, phase_b])
    return int(period), int(phase)

# A reset indicator has phase -q; the clock's p indicator has phase N-1-q.
# Each coincidence gate introduces one step of delay.
P0, gate0_phase = coincidence(N7, -q7, N8, -q8)
phase0 = gate0_phase + 1

Pd, driver_gate_phase = coincidence(N9, -q9, N11, N11 - 1 - q11)
driver_phase = driver_gate_phase + 1

# Counter normalizations: Q=32*h20, p=h0/16 and Q= h11/32, p=h10.
# For separated unit events, a modulus-K counter initially holding Q
# fires one step after event number K-Q, then every K events.
K1 = int(-A[0, 0])
counter1_initial = int(initial[20] * (A[0, 20] / A[0, 15]))
P1 = K1 * Pd
counter1_phase = driver_phase + (K1 - counter1_initial - 1) * Pd + 1
phase1 = counter1_phase + 1  # h8 is a one-step delayed scaled pulse.

K2 = int(-A[10, 10])
counter2_initial = int(initial[11] * A[10, 11])
P2 = K2 * P1
phase2 = phase1 + (K2 - counter2_initial - 1) * P1 + 1

P3, gate3_phase = coincidence(P1, counter1_phase, N7, -q7)
phase3 = gate3_phase + 1

source_periods = [P0, P1, P2, P3]
source_phases = [phase0, phase1, phase2, phase3]
assert all(0 <= ph < per for ph, per in zip(source_phases, source_periods))

# Pulse amplitudes follow directly from gate scales and output weights.
amplitudes = [
    out[0, 7] * (-bias[7]),
    out[1, 8] * A[8, 0] * A[0, 15],
    out[2, 10],
    out[3, 16] * (-bias[16]),
]
rate = int(S["rate"][0])

target_periods, target_phases = [], []
for per, ph in zip(source_periods, source_phases):
    g = gcd(rate, per)
    assert ph % g == 0
    new_per = per // g
    new_ph = ((ph // g) * pow(rate // g, -1, new_per)) % new_per
    target_periods.append(new_per)
    target_phases.append(new_ph)

TW = np.zeros((8, 8), dtype=np.float64)
Tb = np.zeros(8, dtype=np.float64)
TV = np.zeros((4, 8), dtype=np.float64)
Th0 = np.zeros(8, dtype=np.float64)
for j, (per, ph, amp) in enumerate(zip(target_periods, target_phases, amplitudes)):
    q, p = 2*j, 2*j + 1
    TW[q, q], TW[q, p] = 1, -per
    TW[p, q], TW[p, p] = 1, -per
    Tb[q], Tb[p] = 1, 3-per
    Th0[q] = (per - 1 - ph) % per
    Th0[p] = float(ph == 0)
    TV[j, p] = amp

np.savez("/work/answer.npz", W=TW, b=Tb, V=TV,
         c=np.array(S["c"], dtype=np.float64), h0=Th0)
np.save("/work/source_start.npy", np.asarray(initial)[None, :])
padded_target_start = np.zeros((1, 21), dtype=np.float64)
padded_target_start[0, :8] = Th0
np.save("/work/target_start.npy", padded_target_start)

print("Algebraic source (period, phase):", list(zip(source_periods, source_phases)))
print("Re-clocked (period, phase):", list(zip(target_periods, target_phases)))
print("Pulse amplitudes:", amplitudes)
print("Target initial state:", Th0)
print("Target biases:", Tb)
```

> **Reviewer note on this step (code): allowed.** Periods and phases come from weight entries through CRT algebra, and weights are written from a stated pulse-clock design; no network is run or fitted.

**Test harness** (ran the program)

~~~~text
Algebraic source (period, phase): [(56, 54), (495, 395), (2475, 1881), (3465, 3365)]
Re-clocked (period, phase): [(28, 27), (495, 445), (2475, 2178), (3465, 3415)]
Pulse amplitudes: [np.float64(5.0), np.float64(3.0), np.float64(1.0), np.float64(4.0)]
Target initial state: [  0.   0.  49.   0. 296.   0.  49.   0.]
Target biases: [ 1.000e+00 -2.500e+01  1.000e+00 -4.920e+02  1.000e+00 -2.472e+03
  1.000e+00 -3.462e+03]

[passes left 50 of 50; replies left 88 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 3: Astra

I’ll use EXECUTE to check the source’s initial 1,024-step window against the candidate.
```execute
{"networks":["source"],"inputs":"/work/source_start.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 1 inputs x 1 networks = 1 samples.
{"source__outputs": "array of shape [1, 1025, 4]"}
The values are too long to print; they are saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 87 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 4: Astra

I’ll run the candidate from its designed initial state, then compare it with every second source output.
```execute
{"networks":["/work/answer.npz"],"inputs":"/work/target_start.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 1 inputs x 1 networks = 1 samples.
{"answer__outputs": "array of shape [1, 1025, 4]"}
The values are too long to print; they are saved in /work/pass_2.npz.
[passes left 48 of 50; replies left 86 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 5: Astra

I’ll compare the saved EXECUTE outputs. The candidate weights will remain unchanged.
```python
# WHY: Compare already-executed outputs only; do not run a network or fit weights.
import numpy as np
with np.load("/work/pass_1.npz") as f:
    print("Pass 1 keys:", f.files)
    source = f["source__outputs"][0]
with np.load("/work/pass_2.npz") as f:
    print("Pass 2 keys:", f.files)
    target = f["answer__outputs"][0]
difference = target[:513] - source[::2]
print("Compared target steps 0 through 512.")
print("Maximum absolute error:", np.max(np.abs(difference)))
print("Exact equality:", np.array_equal(target[:513], source[::2]))
print("Per-output nonbaseline counts in compared source window:",
      np.count_nonzero(source[::2] != np.asarray(W["c"]), axis=0))
```

> **Reviewer note on this step (code): allowed.** Compares saved EXECUTE outputs only.

**Test harness** (ran the program)

~~~~text
Pass 1 keys: ['source__outputs']
Pass 2 keys: ['answer__outputs']
Compared target steps 0 through 512.
Maximum absolute error: 5.0
Exact equality: False
Per-output nonbaseline counts in compared source window: [0 1 0 0]

[passes left 48 of 50; replies left 85 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 6: Astra

The checked window does not match. I’ll audit the sparse connectivity; the construction may have misread a column in the wrapped matrix display.
```python
# WHY: Audit source connectivity directly from weights to correct any transcription
# error in the analytic mechanism, without using behavior to select new weights.
import numpy as np
import networkx as nx
A = W["W"]
for i in range(len(A)):
    terms = [(int(j), float(A[i,j])) for j in np.flatnonzero(A[i])]
    print(f"h[{i}] <- {terms}; bias={W['b'][i]}; initial={W['h0'][i]}")
G = nx.DiGraph()
G.add_nodes_from(range(len(A)))
for i, j in zip(*np.nonzero(A)):
    G.add_edge(int(j), int(i))
observed = set(np.flatnonzero(np.any(W["V"] != 0, axis=0)))
relevant = set(observed)
for i in observed:
    relevant.update(nx.ancestors(G, i))
print("Directly observed units:", sorted(observed))
print("Output-relevant units:", sorted(relevant))
print("Strongly connected components:",
      sorted([sorted(s) for s in nx.strongly_connected_components(G)]))
```

> **Reviewer note on this step (code): allowed.** Connectivity analysis of the weight matrix only.

**Test harness** (ran the program)

~~~~text
h[0] <- [(0, -5.0), (15, 16.0), (20, 512.0)]; bias=-64.0; initial=0.0
h[1] <- [(1, -9.0), (3, 0.5)]; bias=-1.5; initial=0.0
h[2] <- [(2, 1.0), (9, -0.34375)]; bias=0.03125; initial=0.09375
h[3] <- [(1, -18.0), (3, 1.0)]; bias=0.5; initial=2.0
h[4] <- [(4, 1.0), (13, -3.5)]; bias=16.0; initial=48.0
h[5] <- [(1, 36.0), (3, -2.0)]; bias=0.0; initial=0.0
h[6] <- [(2, -1.0), (9, 0.34375)]; bias=0.0; initial=0.0
h[7] <- [(15, 8.0), (19, 128.0)]; bias=-8.0; initial=0.0
h[8] <- [(0, 0.03125)]; bias=0.0; initial=0.0
h[9] <- [(2, 32.0), (9, -11.0)]; bias=-8.0; initial=0.0
h[10] <- [(8, 2.0), (10, -5.0), (11, 0.03125)]; bias=-4.0; initial=0.0
h[11] <- [(8, 64.0), (10, -160.0), (11, 1.0)]; bias=0.0; initial=32.0
h[12] <- [(12, -8.0), (18, 1.0)]; bias=-40.0; initial=0.0
h[13] <- [(4, 2.0), (13, -7.0)]; bias=-128.0; initial=0.0
h[14] <- [(7, 0.5), (13, 0.125)]; bias=-4.0; initial=0.0
h[15] <- [(5, 1.0), (9, 1.0)]; bias=-1.0; initial=0.0
h[16] <- [(0, 0.125), (19, 32.0)]; bias=-2.0; initial=0.0
h[17] <- [(12, 1.0), (18, -0.125)]; bias=0.0; initial=0.0
h[18] <- [(12, -8.0), (18, 1.0)]; bias=8.0; initial=24.0
h[19] <- [(4, -0.00390625), (13, 0.013671875)]; bias=0.0; initial=0.0
h[20] <- [(0, -0.009765625), (15, 0.03125), (20, 1.0)]; bias=0.0; initial=0.03125
Directly observed units: [np.int64(7), np.int64(8), np.int64(10), np.int64(16)]
Output-relevant units: [0, 1, 2, 3, 4, 5, np.int64(7), np.int64(8), 9, np.int64(10), 11, 13, 15, np.int64(16), 19, 20]
Strongly connected components: [[0, 20], [1, 3], [2, 9], [4, 13], [5], [6], [7], [8], [10, 11], [12, 18], [14], [15], [16], [17], [19]]

[passes left 48 of 50; replies left 84 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 7: Astra

The audit found the error: unit 7 receives unit 15, not unit 17. I’ll correct that weight-derived dependency and verify the full normalized mechanism before rebuilding.
```python
# WHY: Verify the source's normalized recurrence directly against its weights,
# then rebuild using the corrected coincidence dependency. No trajectory fitting
# or network execution is performed.
import numpy as np
from sympy.ntheory.modular import crt
from math import gcd
import shutil

S = W
names = ["q9","p9","q11","p11","q7","p7","r9","r7",
         "d","Q1","P1","z","Q2","P2","g0","g3"]
indices = np.array([3,1,2,9,4,13,5,19,15,20,0,8,11,10,7,16])
scales = np.array([2,4,32,1,1/16,1/32,1,16,1,32,1/16,2,1/32,1,1/8,1/2])
ix = {name: i for i, name in enumerate(names)}
normalized_W = scales[:,None] * S["W"][np.ix_(indices,indices)] / scales[None,:]
normalized_b = scales * S["b"][indices]
normalized_h0 = scales * S["h0"][indices]
normalized_V = S["V"][:,indices] / scales[None,:]

outside = sorted(set(range(21)) - set(indices))
assert np.count_nonzero(S["W"][np.ix_(indices,outside)]) == 0
assert np.count_nonzero(S["V"][:,outside]) == 0

expected_W = np.zeros((16,16))
expected_b = np.zeros(16)
def row(name, coefficients, bias=0):
    for key, value in coefficients.items():
        expected_W[ix[name], ix[key]] = value
    expected_b[ix[name]] = bias

for q,p,N in [("q9","p9",9),("q11","p11",11),("q7","p7",7)]:
    row(q, {q:1,p:-N}, 1)
    row(p, {q:1,p:-N}, 3-N)
row("r9", {"q9":-1,"p9":9})
row("r7", {"q7":-1,"p7":7})
row("d", {"r9":1,"p11":1}, -1)
row("Q1", {"Q1":1,"P1":-5,"d":1})
row("P1", {"Q1":1,"P1":-5,"d":1}, -4)
row("z", {"P1":1})
row("Q2", {"Q2":1,"P2":-5,"z":1})
row("P2", {"Q2":1,"P2":-5,"z":1}, -4)
row("g0", {"d":1,"r7":1}, -1)
row("g3", {"P1":1,"r7":1}, -1)
assert np.array_equal(normalized_W, expected_W)
assert np.array_equal(normalized_b, expected_b)

expected_V = np.zeros((4,16))
for j,name,amp in [(0,"g0",5),(1,"z",3),(2,"P2",1),(3,"g3",4)]:
    expected_V[j,ix[name]] = amp
assert np.array_equal(normalized_V, expected_V)
expected_initial = np.zeros(16)
for name, value in [("q9",4),("q11",3),("q7",3),("Q1",1),("Q2",1)]:
    expected_initial[ix[name]] = value
assert np.array_equal(normalized_h0, expected_initial)

# Event-calendar algebra for the verified mechanism.
def coincide(a, b):
    phase, period = crt([a[0], b[0]], [a[1], b[1]])
    return int(period), int(phase)
def delay(a):
    return a[0], a[1]+1
def divide(a, modulus, initial_count):
    period, phase = a
    return modulus*period, phase + (modulus-initial_count-1)*period + 1

r9 = (9, int(-normalized_h0[ix["q9"]]) % 9)
p11 = (11, int(10-normalized_h0[ix["q11"]]) % 11)
r7 = (7, int(-normalized_h0[ix["q7"]]) % 7)
driver = delay(coincide(r9, p11))
counter1 = divide(driver, 5, int(normalized_h0[ix["Q1"]]))
delayed1 = delay(counter1)
counter2 = divide(delayed1, 5, int(normalized_h0[ix["Q2"]]))
source_calendars = [
    delay(coincide(driver, r7)),
    delayed1,
    counter2,
    delay(coincide(counter1, r7)),
]

rate = int(S["rate"][0])
target_calendars = []
for period, phase in source_calendars:
    assert 0 <= phase < period
    g = gcd(rate, period)
    assert phase % g == 0
    new_period = period // g
    new_phase = (phase // g) * pow(rate // g, -1, new_period) % new_period
    target_calendars.append((new_period, new_phase))

TW = np.zeros((8,8), dtype=np.float64)
Tb = np.zeros(8, dtype=np.float64)
TV = np.zeros((4,8), dtype=np.float64)
Th0 = np.zeros(8, dtype=np.float64)
for j, ((period, phase), amplitude) in enumerate(zip(target_calendars, [5,3,1,4])):
    q, p = 2*j, 2*j+1
    TW[q,q] = TW[p,q] = 1
    TW[q,p] = TW[p,p] = -period
    Tb[q], Tb[p] = 1, 3-period
    Th0[q], Th0[p] = period-1-phase, float(phase == 0)
    TV[j,p] = amplitude

shutil.copyfile("/work/answer.npz", "/work/incorrect_gate_draft.npz")
np.savez("/work/answer.npz", W=TW, b=Tb, V=TV,
         c=np.array(S["c"], dtype=np.float64), h0=Th0)
padded = np.zeros((1,21), dtype=np.float64)
padded[0,:8] = Th0
np.save("/work/target_start.npy", padded)
print("Exact normalized recurrence, readout, and initial-state checks passed.")
print("Source calendars:", source_calendars)
print("Target calendars:", target_calendars)
print("Target h0:", Th0)
```

> **Reviewer note on this step (code): allowed.** Fixes a misread connection by checking the weights exactly and rebuilds analytically; no parameter is solved to match measured outputs.

**Test harness** (ran the program)

~~~~text
Exact normalized recurrence, readout, and initial-state checks passed.
Source calendars: [(693, 691), (495, 395), (2475, 1881), (3465, 3365)]
Target calendars: [(693, 692), (495, 445), (2475, 2178), (3465, 3415)]
Target h0: [  0.   0.  49.   0. 296.   0.  49.   0.]

[passes left 48 of 50; replies left 83 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 8: Astra

The normalized recurrence now matches the source weights exactly. I’ll re-run the corrected candidate.
```execute
{"networks":["/work/answer.npz"],"inputs":"/work/target_start.npy","return":["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 3: 1 inputs x 1 networks = 1 samples.
{"answer__outputs": "array of shape [1, 1025, 4]"}
The values are too long to print; they are saved in /work/pass_3.npz.
[passes left 47 of 50; replies left 82 of 90; tool time used 5 s of 3600 s]
~~~~

### Step 9: Astra

I’ll compare the corrected run and check the submitted arrays’ sizes and numeric bounds.
```python
# WHY: Validate saved EXECUTE results and file properties, without running a
# network or changing weights.
import numpy as np
with np.load("/work/pass_1.npz") as f:
    source = f["source__outputs"][0]
with np.load("/work/pass_3.npz") as f:
    target = f["answer__outputs"][0]
error = np.max(np.abs(target[:513] - source[::2]))
print("Passes 1 and 3: maximum error over target steps 0..512 =", error)
print("Exact equality:", np.array_equal(target[:513], source[::2]))
assert error == 0

shapes = {"W":(8,8), "b":(8,), "V":(4,8), "c":(4,), "h0":(8,)}
with np.load("/work/answer.npz") as f:
    assert set(f.files) == set(shapes)
    for name, shape in shapes.items():
        a = f[name]
        assert a.shape == shape and a.dtype == np.float64
        assert np.all(np.isfinite(a)) and np.max(np.abs(a)) <= 1e12
        assert np.array_equal(a, np.round(a))
        print(name, a.shape, a.dtype, "max magnitude", np.max(np.abs(a)))
print("All submitted values are integers.")
```

> **Reviewer note on this step (code): allowed.** Compares EXECUTE results and checks the file format; weights are unchanged.

**Test harness** (ran the program)

~~~~text
Passes 1 and 3: maximum error over target steps 0..512 = 0.0
Exact equality: True
W (8, 8) float64 max magnitude 3465.0
b (8,) float64 max magnitude 3462.0
V (4, 8) float64 max magnitude 5.0
c (4,) float64 max magnitude 3.0
h0 (8,) float64 max magnitude 296.0
All submitted values are integers.

[passes left 47 of 50; replies left 81 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 10: Astra

The corrected run matches exactly through target step 512. Each integer-state pair implements its derived periodic pulse calendar; I’ll now run the required format check.
```check
{"file":"/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 47 of 50; replies left 80 of 90; tool time used 6 s of 3600 s]
~~~~

### Step 11: Astra

Submitted four two-unit integer pulse clocks derived from the source weights. EXECUTE passes 1 and 3 match exactly through target step 512. The full horizon relies on the periodic-calendar derivation, not a full-run test. CHECK passed.
```submit
{"file":"/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
