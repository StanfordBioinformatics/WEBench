# WHY: Compare already-recorded EXECUTE outputs and verify input coverage; no networks are evaluated.
import numpy as np

selectors = np.asarray(W["selector_bits"], dtype=np.int64)
all_rows = []
per_source = []
for c in range(8):
    errors = []
    for part in range(4):
        pass_number = 4*c + part + 1
        with np.load(f"/work/pass_{pass_number}.npz") as result:
            source = result[f"net{c}__outputs"]
            merged = result["answer__outputs"]
            assert source.shape == merged.shape == (8, 1)
            assert np.isfinite(source).all() and np.isfinite(merged).all()
            errors.append(float(np.max(np.abs(source - merged))))
        rows = np.load(f"/work/inputs_c{c}_part{part}.npy")
        codes = rows[:, selectors] @ (2 ** np.arange(3))
        assert np.all(codes == c)
        all_rows.append(rows)
    per_source.append(max(errors))

rows = np.vstack(all_rows)
assert rows.shape == (256, 8)
assert np.all((rows == 0) | (rows == 1))
assert np.unique(rows, axis=0).shape[0] == 256
print("EXECUTE passes analyzed: 1–32")
print("Distinct Boolean inputs checked:", len(rows))
print("Maximum absolute error by source:", per_source)
print("Overall maximum absolute error:", max(per_source))
