# WHY: Compare existing EXECUTE results only; no network is evaluated or fitted.
import numpy as np
with np.load("/work/pass_1.npz") as f:
    print("Source result keys:", f.files)
    source = f["source__outputs"]
with np.load("/work/pass_2.npz") as f:
    print("Candidate result keys:", f.files)
    target = f["answer__outputs"]
difference = target[:, :257, :] - source[:, ::4, :]
print("Maximum absolute error per test:", np.max(np.abs(difference), axis=(1, 2)))
print("Maximum absolute error per output:", np.max(np.abs(difference), axis=(0, 1)))
print("Exact equality:", np.array_equal(target[:, :257, :], source[:, ::4, :]))
print("Nonbaseline source samples per test/output:",
      np.count_nonzero(source[:, ::4, :] != W["c"][None, None, :], axis=1))
