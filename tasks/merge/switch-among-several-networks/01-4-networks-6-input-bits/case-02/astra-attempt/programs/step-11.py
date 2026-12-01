# WHY: Compare saved EXECUTE outputs and verify coverage; do not run or modify networks.
import numpy as np

seen = set()
max_error = 0.0
for p in range(1, 9):
    c = (p - 1) // 2
    batch = (p - 1) % 2
    with np.load(f"/work/pass_{p}.npz") as results:
        source = results[f"net{c}__outputs"]
        merged = results["answer__outputs"]
        error = float(np.max(np.abs(source - merged)))
        max_error = max(max_error, error)
        assert np.array_equal(source, merged)
    inputs = np.load(f"/work/verify_net{c}_{batch}.npy")
    selectors = np.asarray(W["selector_bits"], dtype=np.int64)
    assert np.all(inputs[:, selectors] @ np.array([1.0, 2.0]) == c)
    for row in inputs:
        key = tuple(row.tolist())
        assert key not in seen
        seen.add(key)
    print(f"Pass {p}: maximum absolute error = {error}")

assert len(seen) == 64
print("Distinct Boolean inputs verified:", len(seen))
print("Overall maximum absolute error:", max_error)
