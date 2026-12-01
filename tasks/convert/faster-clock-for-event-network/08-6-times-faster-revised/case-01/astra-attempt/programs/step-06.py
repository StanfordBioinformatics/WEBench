# WHY: Analyze only outputs returned by EXECUTE; do not evaluate any network.
import numpy as np

s = np.load("/work/pass_1.npz")
t = np.load("/work/pass_2.npz")
print("Pass 1 keys:", s.files)
print("Pass 2 keys:", t.files)
ys = s["source__outputs"][0]
yt = t["answer__outputs"][0]
n = (len(ys) - 1) // 6 + 1
err = np.abs(yt[:n] - ys[:6*n:6])
print("Compared target steps 0 through", n-1)
print("Maximum absolute error:", float(err.max()))
print("Exactly equal:", bool(np.array_equal(yt[:n], ys[:6*n:6])))

base = np.load("/work/answer.npz")["c"]
for label, out in [("source pass 1", ys), ("target pass 2", yt)]:
    print(label)
    for j in range(4):
        events = np.flatnonzero(out[:, j] != base[j])
        print(" output", j, "recorded firing steps:", events.tolist(),
              "recorded values:", np.unique(out[:, j]).tolist())
