# WHY: Analyze only saved EXECUTE outputs and inspect the submission weights.
import numpy as np
with np.load("/work/pass_2.npz") as results:
    source = results["source__outputs"][0]
    candidate = results["answer__outputs"][1]
    error = np.abs(source - candidate)
    print("Compared steps:", source.shape[0])
    print("Maximum absolute error by output:", error.max(axis=0))
    print("Exactly equal:", np.array_equal(source, candidate))
    print("Entries exceeding 1e-6:", np.count_nonzero(error > 1e-6))

with np.load("/work/answer.npz") as answer:
    print("Submitted arrays:")
    for name in answer.files:
        a = answer[name]
        print(name, a.shape, a.dtype, "max_abs =", np.max(np.abs(a)))
        assert a.dtype == np.float64
        assert np.all(np.isfinite(a))
        assert np.max(np.abs(a)) <= 1e12
