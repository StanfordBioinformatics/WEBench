# WHY: Write the final head-only repair from the stated weight-derived bias compensation and norm-capped tensor-transfer design.
import numpy as np
w=np.load("/work/weights.npz")
z=np.load("/work/repair_operators.npz")
candidate=np.load("/work/candidate_ar08_0.1.npz")
victims=np.array([6,7])
F=w["fc2_w"].copy()
b=w["fc2_b"].copy()
Fc=F-F.mean(0)
p=np.array([5,6,7,8,7,6,5],dtype=np.float64)/8
C=w["conv6_w"][:,:,:,0]@p
# Positive adjoint coefficient path; no input or network activation is computed.
R=np.maximum(Fc,0)@w["fc1_w"]
R=np.maximum(R,0)@C
R=np.maximum(R,0)
bias_compensation=-R@z["r"]
dF=candidate["fc2_w"]-F
db=candidate["fc2_b"]-b
upstream_relative_edit=np.linalg.norm(z["deltaB"])/np.linalg.norm(w["conv5_w"])
head_relative_edit=np.linalg.norm(dF[victims],axis=1)/np.linalg.norm(Fc[victims],axis=1)
alpha=min(1.0,upstream_relative_edit/head_relative_edit.max())
F[victims]+=alpha*dF[victims]
b[victims]+=bias_compensation[victims]+alpha*db[victims]
mask=np.zeros(12,dtype=np.float64)
mask[victims]=1.
np.savez("/work/answer.npz",mask=mask,
         fc2_w=np.asarray(F,dtype=np.float64),
         fc2_b=np.asarray(b,dtype=np.float64))
a=np.load("/work/answer.npz")
assert set(a.files)=={"mask","fc2_w","fc2_b"}
assert all(a[k].dtype==np.float64 and np.isfinite(a[k]).all() for k in a.files)
assert np.array_equal(a["mask"],mask) and mask.sum()==2
keep=np.setdiff1d(np.arange(12),victims)
assert np.array_equal(F[keep],w["fc2_w"][keep])
assert np.array_equal(b[keep],w["fc2_b"][keep])
print("mask:",mask)
print("transfer multiplier:",alpha)
print("victim weight relative edits:",np.linalg.norm((F-w["fc2_w"])[victims],axis=1)/np.linalg.norm(Fc[victims],axis=1))
print("victim bias increments:",(b-w["fc2_b"])[victims])
print("file:", "/work/answer.npz")
