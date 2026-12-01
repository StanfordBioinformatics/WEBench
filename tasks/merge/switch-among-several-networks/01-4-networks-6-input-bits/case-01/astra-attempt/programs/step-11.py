# WHY: Compare recorded EXECUTE outputs and verify input coverage; no network is evaluated here.
import itertools
import numpy as np

all_inputs = []
errors = []
for c in range(4):
    source_errors = []
    for part in range(2):
        p = 2*c + part + 1
        with np.load(f"/work/pass_{p}.npz") as result:
            difference = result["answer__outputs"] - result[f"net{c}__outputs"]
            source_errors.append(float(np.max(np.abs(difference))))
        all_inputs.append(np.load(f"/work/inputs_c{c}_part{part}.npy"))
    errors.extend(source_errors)
    print(f"net{c}: maximum absolute error = {max(source_errors)}")

X = np.concatenate(all_inputs, axis=0)
observed = set(map(tuple, X.tolist()))
expected = set(itertools.product([0.0, 1.0], repeat=6))
assert len(X) == 64 and observed == expected
print("Coverage: all 64 Boolean inputs, each tested once.")
print("Overall maximum absolute error:", max(errors))
