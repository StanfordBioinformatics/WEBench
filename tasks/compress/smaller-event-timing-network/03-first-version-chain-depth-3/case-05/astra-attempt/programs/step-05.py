# WHY: Compare only EXECUTE-returned outputs, check initial-state invariants,
# and document the algebraic equivalence. This does not execute a network.
import numpy as np

with np.load("/work/pass_1.npz") as f:
    print("Pass 1 keys:", f.files)
    source_outputs = f["source__outputs"].copy()
with np.load("/work/pass_2.npz") as f:
    print("Pass 2 keys:", f.files)
    candidate_outputs = f["answer__outputs"].copy()

difference = np.abs(source_outputs - candidate_outputs)
print("Compared output scalars:", difference.size)
print("Maximum absolute error:", difference.max())
print("Exact array equality:", np.array_equal(source_outputs, candidate_outputs))
assert np.array_equal(source_outputs, candidate_outputs)

with np.load("/work/answer.npz") as f:
    candidate = {k: f[k].copy() for k in f.files}
with np.load("/work/normalized_source.npz") as f:
    initial = f["h0"].copy()

r, pulse = candidate["h0"][:2]
assert (int(r) + 1) % 13 == initial[0]
assert (int(r) + 1) % 10 == initial[2]
assert 0 <= r < 129 and pulse == initial[4] == 0
for x, p, maximum in [(initial[0], initial[1], 12),
                       (initial[2], initial[3], 9),
                       (initial[5], initial[6], 7),
                       (initial[7], initial[8], 8),
                       (initial[9], initial[10], 7)]:
    assert x == int(x) and 0 <= x < maximum and p == 0
assert all(a.dtype == np.float64 and np.isfinite(a).all()
           and np.max(np.abs(a)) <= 1e12 for a in candidate.values())

proof = """Eight-unit construction and invariant proof

Positive diagonal scaling and removal of non-output ancestors give the
11-unit normal form printed by the construction block.

For any integer N >= 3, on the invariant set
  0 <= x <= N-1, p = 1{x=N-1},
the pair
  x' = relu(x-N*p+1),
  p' = relu(x-N*p-(N-3))
advances x modulo N and preserves the pulse indicator. This follows by
splitting into x <= N-3, x=N-2, and x=N-1.

The source's first two pairs are these clocks with N=13 and N=10.
The source coincidence variable obeys e'=relu(p+q-1).

Let r be the target's period-130 phase and P its terminal pulse.
Maintain a=(r+1) mod 13 and b=(r+1) mod 10.
The supplied initial states satisfy these relations and e=P.
Modulo-phase advancement preserves both relations.
By coprimality, p=q=1 exactly when r=128. Hence the source e' and
target P' agree universally on the phase invariant. Induction gives e=P
at every step.

All six downstream coordinates have exactly the same initial states and
exactly the same scaled recurrence coefficients, driven by e or P.
The output map is also preserved by the coordinate changes.

For each downstream pair with K in {7,8,7}, its recurrence is
  x'=relu(x-K*p+u), p'=relu(x-K*p+u-(K-1)).
For integer x in [0,K], p=1{x=K}, and u in {0,1}, the same invariant holds
after the transition. Thus all retained states stay small integers in
normalized coordinates, and the original coordinates are dyadic
rescalings. All relevant arithmetic is exact in float64.

Measurement: EXECUTE passes 1 and 2 agree exactly on all 4,100 returned
output scalars (steps 0 through 1024). No later-step execution was performed;
the extension to all graded steps follows from the invariant above.
"""
with open("/work/equivalence.txt", "w") as f:
    f.write(proof)
print("Saved invariant proof to /work/equivalence.txt")
