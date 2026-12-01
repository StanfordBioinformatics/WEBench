# WHY: Compare already-measured EXECUTE outputs and inspect the submission;
# this performs no network execution and does not alter the candidate.
import numpy as np
s = np.load("/work/pass_1.npz")
t = np.load("/work/pass_2.npz")
print("Pass 1 keys:", s.files)
print("Pass 2 keys:", t.files)
ys = s["source__outputs"]
yt = t["answer__outputs"]
print("Maximum absolute error:", np.max(np.abs(ys-yt)))
print("Exactly equal:", np.array_equal(ys, yt))
for j in range(4):
    event_steps = np.flatnonzero(ys[0,:,j] != W["c"][j])
    print(f"Output {j}: measured event steps =", event_steps.tolist())

a = np.load("/work/answer.npz")
print("Submission tensors:", [(k,a[k].shape,str(a[k].dtype)) for k in a.files])
print("Maximum tensor entry magnitude:", max(np.max(np.abs(a[k])) for k in a.files))
