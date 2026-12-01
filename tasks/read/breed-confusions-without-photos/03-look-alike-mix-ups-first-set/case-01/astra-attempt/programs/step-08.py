# WHY: Assess robustness of color descriptors to structurally defined head projections, using weights only.
import numpy as np
from scipy.special import expit
A=np.load("/work/weights_copy.npz")
F=A["fc2_w"]; H=A["fc1_w"]
R=A["conv1_w"].sum((2,3))
whiten=R@np.linalg.inv(R.T@R)
B=[]
for i in [6,5,4,3,2]:
    K=A[f"conv{i}_w"]
    if i==4:
        T=np.zeros((96,96))
        for g in range(4):
            T[g*24:(g+1)*24,g*24:(g+1)*24]=K[g*24:(g+1)*24].sum((2,3))
        T+=np.eye(96)
    else:T=K.sum((2,3))
    B.append(T)
r=H.sum(1)/(np.linalg.norm(H,axis=1)+1e-12)
print("fc1 row-sum/norm quantiles",np.quantile(r,[0,.1,.25,.5,.75,.9,1]))
masks={
    "all":np.ones(128),
    "positive_row_sum":(r>0).astype(float),
    "soft_row_sum":expit(r),
    "positive_row_bias":(A["fc1_b"]>0).astype(float),
    "positive_output_coefficients":None,
}
for name,mask in masks.items():
    D=np.maximum(F,0)@H if mask is None else (F*mask)@H
    for T in B:
        T=T-T.mean(0)-T.mean(1,keepdims=True)+T.mean()
        D=D@T
    print("\n",name)
    for q in [[0,3,5,6],[1,2,4,7]]:
        C=(D[q]-D[q].mean(0))@whiten
        C/=np.linalg.norm(C,axis=1,keepdims=True)+1e-12
        print(q,"RGB",np.round(C,3))
        print("lightness, red-green, red-blue",
              np.round(np.c_[C.sum(1),C[:,0]-C[:,1],C[:,0]-C[:,2]],3))
# Verify that the working copy was not modified.
print("All original arrays unchanged:",
      all(np.array_equal(np.asarray(W[k]),A[k]) for k in W))
