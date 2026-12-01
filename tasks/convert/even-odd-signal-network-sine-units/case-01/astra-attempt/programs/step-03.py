# WHY: Measure numerical agreement using existing EXECUTE results only;
# this neither runs a network nor changes the transported weights.
import numpy as np

with np.load("/work/pass_1.npz") as results:
    error = np.abs(results["source__outputs"] - results["answer__outputs"])
    print("Pass 1 maximum absolute output error:", float(error.max()))
    assert np.all(error <= 1e-7)
