# WHY: Compare outputs returned by EXECUTE, without evaluating either network.
import numpy as np
import json

with np.load("/work/pass_1.npz") as f:
    source = f["source__outputs"].copy()
with np.load("/work/pass_2.npz") as f:
    target = f["answer__outputs"].copy()

error = np.abs(source - target)
print("Compared steps: 0 through 1024")
print("Exactly equal:", np.array_equal(source, target))
print("Maximum absolute error:", float(error.max()))
print("Per-output maximum errors:", error.max(axis=(0, 1)))
assert np.array_equal(source, target)

with np.load("/work/answer.npz") as f:
    print("Largest submitted entry magnitude:",
          max(float(np.abs(f[k]).max()) for k in f.files))
    print("Dtypes:", {k: str(f[k].dtype) for k in f.files})

proof = """Weight-derived equivalence argument
==================================
For a period L clock:
 s'=ReLU(s-L*p+1), p'=ReLU(s-L*p+3-L).
On s in {0,...,L-1}, p=[s=L-1], this is cyclic increment.
All initial primitive-clock pairs satisfy this invariant.

For a K-event counter:
 s'=ReLU(s-K*p+e), p'=ReLU(s-K*p+e-(K-1)).
On s in {0,...,K}, p=[s=K], with e binary, this increments
the residue s-K*p by e and pulses at each wrap. A pulse clears
on the next update, including when e=0.

Normalized source weight equations were checked exactly in the construction.
The relevant primitive clocks have (period, pulse residue):
 A=(10,8), C=(11,4), D=(8,4).
The delay identity ReLU(L*p-s)=p holds on each clock invariant.

Z is the one-step-delayed coincidence of A and C.
CRT gives its period 110 and first pulse 49.
M counts five Z events, from initial count zero.
Its period is 550 and first pulse is 49+1+4*110=490.
N counts seven M events, from initial count three.
Its period is 3850 and first pulse is 490+1+3*550=2141.
Dd is D delayed one step, hence has residue 5 modulo 8.
Q is the one-step-delayed coincidence of N and Dd.
CRT gives its period 15400 and first pulse 2142.
All these first pulses lie strictly between zero and their periods;
their initial pulse coordinates are zero, as required.

The output vector is c + (4*N,5*Q,3*M,5*Z).
Each submitted pair implements the general clock invariant with exactly
the corresponding period and first-pulse residue. Thus equality follows
for all nonnegative integer times, not only the graded interval.

Submitted states and arithmetic remain small integers: clock states are
bounded by 15399, pulses are binary, and all readout values are integers.
Consequently float64 arithmetic is exact throughout this construction.

Measured verification: EXECUTE passes 1 and 2 returned identical outputs
at steps 0 through 1024. No 300000-step execution was performed here.
"""
with open("/work/equivalence.txt", "w") as f:
    f.write(proof)
with open("/work/measured_check.json", "w") as f:
    json.dump({"passes": [1, 2], "last_step": 1024,
               "maximum_absolute_error": float(error.max()),
               "exact_equality": bool(np.array_equal(source, target))}, f)
