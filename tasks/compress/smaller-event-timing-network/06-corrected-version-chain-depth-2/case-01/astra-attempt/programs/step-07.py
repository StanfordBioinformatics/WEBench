# WHY: CLOCK-IDENTITY-CORRECTION — derive the pulse bias from the source's
# weight identities, independently of EXECUTE values. No trajectory is run.
import numpy as np
import sympy as sp

d = np.load("/work/live_normalization.npz")
A, B = d["A"], d["B"]
ix = {name: i for i, name in enumerate(d["names"].tolist())}

# Every source clock has identical counter/pulse weight rows and
# b_p - b_q = -(P-2), encoding p = relu(q-(P-2)).
for qname, pname in [("qa", "pa"), ("qb", "pb"), ("qc", "pc")]:
    q, p = ix[qname], ix[pname]
    P = -A[q, p]
    assert np.array_equal(A[q], A[p])
    assert B[q] == 1
    assert B[p] - B[q] == 2 - P

# Symbolically derive the pulse preactivation from the counter preactivation.
q, p, P = sp.symbols("q p P", real=True)
counter_pre = q - P*p + 1
pulse_pre = sp.expand(counter_pre - (P - 2))
assert sp.simplify(pulse_pre - (q - P*p + 3 - P)) == 0
print("Derived pulse preactivation:", pulse_pre)
print("Invariant: 0 <= q <= P-1 integer; p = 1 iff q = P-1.")
print("For p=0, q increments; at q=P-1,p=1, both coordinates reset to zero.")

with np.load("/work/answer.npz") as f:
    answer = {key: f[key].copy() for key in f.files}
for j in range(4):
    qidx, pidx = 2*j, 2*j + 1
    period = -answer["W"][qidx, pidx]
    answer["b"][pidx] = answer["b"][qidx] - (period - 2)
    assert np.array_equal(answer["W"][qidx], answer["W"][pidx])
    assert answer["b"][pidx] - answer["b"][qidx] == 2 - period
np.savez("/work/answer.npz", **answer)
print("Corrected biases:", answer["b"])
