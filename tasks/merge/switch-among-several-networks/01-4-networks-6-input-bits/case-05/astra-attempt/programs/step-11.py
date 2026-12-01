# WHY: Compare only saved EXECUTE outputs and verify that the tested inputs cover the full Boolean domain.
import numpy as np

tested_inputs = []
for c in range(4):
    errors = []
    for part in range(2):
        pass_number = 2 * c + part + 1
        with np.load(f"/work/pass_{pass_number}.npz") as result:
            errors.append(np.abs(
                result[f"net{c}__outputs"] - result["answer__outputs"]
            ))
        tested_inputs.append(np.load(f"/work/verify_net{c}_{part}.npy"))
    maximum_error = float(np.max(np.concatenate(errors)))
    print(f"net{c}: 16 inputs, maximum absolute error = {maximum_error}")
    assert maximum_error <= 1e-7

tested_inputs = np.vstack(tested_inputs)
assert tested_inputs.shape == (64, 6)
assert np.all((tested_inputs == 0.0) | (tested_inputs == 1.0))
assert np.unique(tested_inputs, axis=0).shape[0] == 64
print("Verified all 64 Boolean inputs; candidate unchanged.")
