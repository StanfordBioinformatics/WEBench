# WHY: Measure robustness of pairwise filter-weight contrasts to predeclared, bias-derived algebraic rescalings.
import numpy as np
from scipy.special import expit
np.set_printoptions(precision=3,suppress=True,linewidth=180)
F=np.array(W["fc2_w"])
for q in [[0,3,5,6],[1,2,4,7]]: F[q]-=F[q].mean(axis=0)
K1=np.array(W["conv1_w"])
props=np.load("/work/filter_properties.npz")
rgb=K1.sum(axis=(2,3))
features=np.column_stack([rgb,props["DC_norm"],props["lum_AC"],props["frequency"]])
features-=features.mean(axis=0)
features/=np.linalg.norm(features,axis=0)
names=["R","G","B","color_DC","lum_texture","frequency"]
M={}; norms={}
for l in range(1,7):
    K=np.array(W[f"conv{l}_w"])
    norms[l]=np.linalg.norm(K.reshape(K.shape[0],-1),axis=1)
    if l in [2,3,5,6]: M[l]=K.sum(axis=(2,3))
M[4]=np.zeros((96,96))
for group in range(4):
    sl=slice(group*24,(group+1)*24)
    M[4][sl,sl]=W["conv4_w"][sl].sum(axis=(2,3))
out={}
print("Columns",names)
for temp in [.25,.5,1.,2.,4.]:
  for mode in ["signed_centered","positive_contrast"]:
    H=np.array(W["fc1_w"])
    gate=expit(W["fc1_b"]/(temp*np.linalg.norm(H,axis=1)+1e-12))
    X=(F*gate)@H
    for l in [6,5,4,3,2]:
        b=np.asarray(W[f"conv{l}_b"])
        scale=np.sqrt(norms[l]**2+(1 if l==4 else 0))
        gate=expit(b/(temp*scale+1e-12))
        X=X*gate
        if mode=="positive_contrast": X=np.maximum(X,0)
        A=M[l].copy()
        if mode=="signed_centered": A-=A.mean(axis=1,keepdims=True)
        if l==4: A+=np.eye(96)
        X=X@A
        for q in [[0,3,5,6],[1,2,4,7]]: X[q]-=X[q].mean(axis=0)
    X*=expit(W["conv1_b"]/(temp*norms[1]+1e-12))
    out[f"{mode}_{temp}"]=X
    X=X/(np.linalg.norm(X,axis=1,keepdims=True)+1e-12)
    print("\n",mode,temp,"\n",X@features)
    print("Pair differences [0-3,5-6,1-4,2-7]:\n",
          (X[[0,5,1,2]]-X[[3,6,4,7]])@features)
np.savez("/work/bias_scaled_paths.npz",**out)
