# WHY: Inspect possible edit rows and their weight-only relationships, including exact inactivity certificates for g >= 0.
import numpy as np
A = np.asarray(W["fc1_w"], dtype=np.float64)
b = np.asarray(W["fc1_b"], dtype=np.float64)
d = np.asarray(W["fc2_w"][1] - W["fc2_w"][0])
R = np.column_stack((A, b))
Rn = R / np.linalg.norm(R, axis=1)[:, None]
print("Small-output cat rows:")
for i in sorted(np.flatnonzero(d < 0), key=lambda i: abs(d[i]))[:16]:
    print(i, "d", round(float(d[i]), 5),
          "range", np.round([A[i].min(), A[i].max()], 4),
          "positive entries", int((A[i] > 0).sum()),
          "positive norm", round(float(np.linalg.norm(np.maximum(A[i], 0))), 4),
          "bias", round(float(b[i]), 5),
          "identically inactive certificate", bool(np.all(A[i] <= 0) and b[i] <= 0))
for i in [2, 90, 92, 64, 66, 67, 76, 82, 102, 113, 18, 65, 95, 119]:
    cos = Rn @ Rn[i]
    print("\nrow", i, "dog-minus-cat", round(float(d[i]), 4))
    ids = np.argsort(cos)[-9:][::-1]
    print("nearest rows", [(int(j), round(float(cos[j]), 3), round(float(d[j]), 3)) for j in ids])
    ids = np.argsort(A[i])[-12:][::-1]
    print("positive feature weights", [(int(j), round(float(A[i,j]), 3)) for j in ids])
    ids = np.argsort(A[i])[:8]
    print("negative feature weights", [(int(j), round(float(A[i,j]), 3)) for j in ids])
print("\nconv6 feature biases and norms for exceptional channels")
B = np.asarray(W["conv6_w"]).reshape(128, -1)
for j in [69,24,81,3,105,106,50,38,68,80,58,122,98,86,47,56,91,33,92]:
    print(j, round(float(W["conv6_b"][j]), 3),
          round(float(np.linalg.norm(B[j])), 3),
          round(float(W["attn_q"][j]), 3))
