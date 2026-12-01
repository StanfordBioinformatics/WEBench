# WHY: Compare already-measured outputs and inspect the saved submission.
import numpy as np
a = np.load("/work/pass_1.npz")
b = np.load("/work/pass_2.npz")
print("Pass 1 keys:", a.files)
print("Pass 2 keys:", b.files)
ys = a["source__outputs"]
yt = b["answer__outputs"]
assert ys.shape == yt.shape == (4,1025,4)
err = np.abs(ys-yt)
print("Maximum error per test:", err.max(axis=(1,2)))
print("Bitwise equal arrays:", np.array_equal(ys,yt))
for k in range(4):
    print("Test", k, "measured nonbaseline counts:",
          np.count_nonzero(ys[k] != W["c"], axis=0))
    print("Test", k, "measured output values:",
          [np.unique(ys[k,:,j]).tolist() for j in range(4)])
ans = np.load("/work/answer.npz")
for name in ans.files:
    arr = ans[name]
    assert arr.dtype == np.float64 and np.all(np.isfinite(arr))
    assert np.max(np.abs(arr), initial=0) <= 1e12
    assert np.all(arr == np.rint(arr))
    print(name, arr.shape, "max magnitude", np.max(np.abs(arr), initial=0))
