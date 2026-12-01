# WHY: EXECUTE-COMPARISON — compare outputs already returned by EXECUTE;
# no network evaluation or behavior-based fitting is performed.
import numpy as np
with np.load("/work/pass_1.npz") as a, np.load("/work/pass_2.npz") as b:
    print("Pass 1 keys:", a.files)
    print("Pass 2 keys:", b.files)
    ys = a["source__outputs"]
    yt = b["answer__outputs"]
    print("Exactly equal:", np.array_equal(ys, yt))
    print("Maximum absolute error:", np.max(np.abs(ys - yt)))
    print("Per-output maximum error:", np.max(np.abs(ys - yt), axis=(0, 1)))
    print("Steps compared:", ys.shape[1])
