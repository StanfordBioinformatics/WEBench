# WHY: Compare spatially constant and varying components of parameter paths to the head.
# This only contracts weight tensors.
import numpy as np
w=np.load("/work/source_weights.npz")
c=np.load("/work/centering.npz")
B=w["fc2_w"]@w["fc1_w"]*.5
for i in [6,5,4,3,2,1]:
    K=w[f"conv{i}_w"]
    if i==4:
        full=np.zeros((96,96,3,3))
        for g in range(4):full[24*g:24*g+24,24*g:24*g+24]=K[24*g:24*g+24]
        K=full
    T=np.einsum("ao,oiyx->aiyx",B,K)
    f=np.linalg.norm(T.mean((2,3)))**2*K.shape[2]*K.shape[3]/np.linalg.norm(T)**2
    print("layer",i,"head-path constant spatial fraction",round(f,4),
          "path norm",round(np.linalg.norm(T),4))
    if i==4:
        B=B@(.75*(np.eye(96)+c["S4"]))
    elif i>1:
        B=B@c[f"S{i}"]*({3:.85}.get(i,.5))
print("class path first-filter norms",np.round(np.linalg.norm(B,axis=0),3))
np.save("/work/first_importance.npy",np.linalg.norm(B,axis=0))
