# WHY: Analyze saved EXECUTE outputs and verify input coverage; no network is run or weights changed.
import numpy as np

selectors = np.asarray(W["selector_bits"], dtype=np.int64)
seen = []
maximum_error = 0.0

for c in range(8):
    source_error = 0.0
    for batch in range(4):
        pass_number = 4*c + batch + 1
        with np.load(f"/work/pass_{pass_number}.npz") as result:
            source = result[f"net{c}__outputs"]
            merged = result["answer__outputs"]
            assert source.shape == merged.shape == (8, 1)
            assert np.isfinite(source).all() and np.isfinite(merged).all()
            error = float(np.max(np.abs(source - merged)))
        source_error = max(source_error, error)

        inputs = np.load(f"/work/inputs_c{c}_b{batch}.npy")
        assert inputs.shape == (8, 8)
        assert np.all((inputs == 0.0) | (inputs == 1.0))
        assert np.all(inputs[:, selectors] @ np.array([1, 2, 4]) == c)
        seen.extend(map(tuple, inputs.tolist()))

    maximum_error = max(maximum_error, source_error)
    print(f"net{c}: 32 routed inputs, maximum absolute error = {source_error}")

assert len(seen) == len(set(seen)) == 256
assert maximum_error <= 1e-7
print("Complete Boolean domain verified: 256 unique inputs.")
print("Overall maximum absolute error:", maximum_error)
