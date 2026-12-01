# WHY: Analyze spatial weight structure and the exact reflect-blur matrix; no image or network evaluation is performed.
import numpy as np
from scipy.linalg import svdvals
d = np.load("/work/source_weights.npz")
w = d["conv1_w"]
np.set_printoptions(precision=3, suppress=True, linewidth=160)
print("Conv1 RGB-summed spatial filters:")
for i in range(32):
    print(i, "bias", round(float(d["conv1_b"][i]),3),
          "RGB DC", w[i].sum((1,2)),
          "filter\n", w[i].sum(0))
print("Spatial singular values:", svdvals(w.reshape(96,15)))
b=d["cam_blur"]
B=np.zeros((64,64))
for i in range(64):
    for delta,coeff in zip(range(-5,6),b):
        j=i+delta
        if j<0: j=-j
        if j>=64: j=126-j
        B[i,j]+=coeff
print("Reflect-blur singular-value extrema:", svdvals(B)[[0,-1]])
print("Maximum DC error:",np.max(abs(B.sum(1)-1)))
np.save("/work/blur_matrix.npy",B)
