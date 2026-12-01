# WHY: Compare only EXECUTE-produced outputs and check the source's normalized weight identities; no recurrence is evaluated here.
import numpy as np

r = np.load("/work/pass_1.npz")
print("EXECUTE arrays:", r.files)
source = r["source__outputs"][0]
candidate = r["answer__outputs"][1]
print("Pass 1 maximum absolute error:", np.max(np.abs(source-candidate)))
print("Pass 1 per-output maximum errors:", np.max(np.abs(source-candidate), axis=0))
print("Pass 1 exact equality:", np.array_equal(source, candidate))
for j in range(4):
    print(f"Source output {j}: observed values/counts",
          np.unique(source[:, j], return_counts=True))

d = np.load("/work/algebraic_design.npz")
A, b, z0, V = (d[n] for n in ("A", "b", "z0", "V"))
expected_A = np.zeros_like(A)
expected_b = np.zeros_like(b)
for p, q, L in [(0, 1, 7), (2, 3, 6), (4, 5, 13)]:
    expected_A[p, [p, q]] = [1, -L]
    expected_A[q, [p, q]] = [1, -L]
    expected_b[p] = 1
    expected_b[q] = 3-L
for out, p, q, L in [(6, 4, 5, 13), (7, 0, 1, 7)]:
    expected_A[out, [p, q]] = [-1, L]
for out, left, right in [(8, 3, 6), (13, 7, 12)]:
    expected_A[out, [left, right]] = [1, 1]
    expected_b[out] = -1
for p, q, e, M in [(9, 10, 8, 5), (11, 12, 10, 5), (14, 15, 13, 7)]:
    expected_A[p, [p, q, e]] = [1, -M, 1]
    expected_A[q, [p, q, e]] = [1, -M, 1]
    expected_b[q] = 1-M
assert np.array_equal(A, expected_A)
assert np.array_equal(b, expected_b)
assert np.array_equal(z0, [2,0,2,0,1,0,0,0,0,3,0,3,0,0,1,0])
assert np.array_equal(V[:, [10, 8, 15, 13]], np.diag([3,4,2,5]))
assert np.count_nonzero(V) == 4
print("All normalized source weight identities verified exactly.")
