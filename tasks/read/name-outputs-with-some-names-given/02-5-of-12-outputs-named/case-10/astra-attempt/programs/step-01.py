# WHY: Inspect supplied arrays and output-weight similarities to the named breed anchors.
import numpy as np
print("Arrays:", [(k, v.shape) for k,v in W.items()])
print("Known:", W["known_units"])
F=W["fc2_w"]
print("fc2 biases:", np.round(W["fc2_b"],4))
print("fc2 row norms:", np.round(np.linalg.norm(F,axis=1),4))
C=np.corrcoef(F)
np.set_printoptions(precision=3,suppress=True,linewidth=180)
print("fc2 row correlations:\n", C)
for k in ["fc1_w","fc1_b","attn_q"]:
    x=W[k]
    print(k, "min/max/mean/std",x.min(),x.max(),x.mean(),x.std())
np.savez("/work/weights.npz",**W)
