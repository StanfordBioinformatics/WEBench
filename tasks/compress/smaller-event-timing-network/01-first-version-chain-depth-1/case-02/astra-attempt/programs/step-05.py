# WHY: Compare EXECUTE results for the two designated initial states.
import numpy as np
with np.load("/work/pass_1.npz") as results:
    print("Result keys:", results.files)
    source = results["source__outputs"][0]
    candidate = results["answer__outputs"][1]
    error = np.abs(source - candidate)
    print("Compared steps:", source.shape[0])
    print("Maximum absolute error by output:", error.max(axis=0))
    print("Exactly equal:", np.array_equal(source, candidate))
    print("Entries exceeding 1e-6:", np.count_nonzero(error > 1e-6))
