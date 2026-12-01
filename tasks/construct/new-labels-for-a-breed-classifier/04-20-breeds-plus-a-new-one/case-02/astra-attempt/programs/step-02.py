# WHY: Measure weight-only relationships relevant to color/coat analogies and head calibration.
import numpy as np
A = np.asarray(W["fc2_w"], dtype=np.float64)
b = np.asarray(W["fc2_b"], dtype=np.float64)
F = np.asarray(W["fc1_w"], dtype=np.float64)
fb = np.asarray(W["fc1_b"], dtype=np.float64)
Ac = A-A.mean(0)
norm2 = np.sum(Ac**2,axis=1)
rs = Ac.sum(1)
M = np.column_stack([np.ones(20), norm2])
coef = np.linalg.lstsq(M, rs, rcond=None)[0]
print("centered row sum vs norm squared:",coef,"correlation",np.corrcoef(rs,norm2)[0,1])
print("residuals",np.round(rs-M@coef,3))
print("fc1 row norm quantiles",np.quantile(np.linalg.norm(F,axis=1),[0,.1,.25,.5,.75,.9,1]))
print("fc1 row sum quantiles",np.quantile(F.sum(1),[0,.1,.25,.5,.75,.9,1]))
print("fc2 column norm quantiles",np.quantile(np.linalg.norm(Ac,axis=0),[0,.1,.25,.5,.75,.9,1]))
print("fc1/2 squared norm correlation",np.corrcoef(np.sum(F*F,axis=1),np.sum(Ac*Ac,axis=0))[0,1])
print("weight cosine matrix:")
C = Ac@Ac.T
print(np.array2string(C/np.sqrt(np.outer(norm2,norm2)),precision=2,max_line_width=180))
dirs = {
    "red_minus_gray_cat":Ac[0]-Ac[5],
    "brown_minus_black_large_dog":Ac[13]-Ac[15],
    "white_fluffy_minus_white_short":Ac[17]-Ac[6],
    "gray_fluffy_minus_gray_short":Ac[12]-Ac[5],
    "long_minus_short_masked_dog":Ac[12]-Ac[16],
    "small_longcoat_minus_large_longcoat":Ac[19]-Ac[13],
}
keys=list(dirs)
V=np.array([dirs[k] for k in keys])
V=V/np.linalg.norm(V,axis=1,keepdims=True)
print("analogy directions",keys)
print(np.round(V@V.T,3))
for k in ["fc1_w","fc1_b","fc2_w","fc2_b"]:
    np.save("/work/"+k+".npy",np.asarray(W[k]))
