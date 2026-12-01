# WHY: Compare head directions under convolution-derived weight metrics, without evaluating any input.
import numpy as np
A = np.asarray(W["fc1_w"], dtype=np.float64)
d = np.asarray(W["fc2_w"][1] - W["fc2_w"][0])
B = np.asarray(W["conv6_w"]).reshape(128, -1)
Bs = np.asarray(W["conv6_w"]).sum(axis=(2,3))
for name, M in [("raw", np.eye(128)), ("conv6 full-filter", B), ("conv6 spatial-sum", Bs)]:
    Q = A @ M
    norms = np.linalg.norm(Q, axis=1)
    Qn = Q / norms[:,None]
    direction = d @ Q
    direction /= np.linalg.norm(direction)
    align = Qn @ direction
    pos = np.flatnonzero(d > 0)
    ids = pos[np.argsort(align[pos])[:15]]
    print(name, "least species-aligned dog rows")
    print([(int(i), round(float(align[i]),3), round(float(d[i]),3)) for i in ids])
    for i in [2,90,92]:
        cs = Qn @ Qn[i]
        inds = np.argsort(cs)[-10:][::-1]
        print("nearest", i, [(int(j), round(float(cs[j]),3)) for j in inds])
print("Donor upper-bound coefficients |d_i|*||positive(row_i,b_i)||:")
for i in [70,80,74,117,46,19,123]:
    coeff = abs(d[i])*np.linalg.norm(np.maximum(np.r_[A[i],W["fc1_b"][i]],0))
    print(i, float(coeff))
