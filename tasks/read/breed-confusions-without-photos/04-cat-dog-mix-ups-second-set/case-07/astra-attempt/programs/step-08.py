# WHY: Factor classifier-derived directions through weight matrices with nonnegative least squares; no examples, outputs, or measured activations are used.
import numpy as np
from scipy.optimize import nnls
w=np.load("/work/weights_copy.npz")
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A=w["fc2_w"]-w["fc2_w"].mean(0)
cs=[w[f"conv{i}_w"].sum((2,3)) for i in range(1,7)]
G=np.zeros((96,96))
for g in range(4):G[g*24:g*24+24,g*24:g*24+24]=cs[3][g*24:g*24+24]
chain=[w["fc1_w"],cs[5],cs[4],np.eye(96)+.5*G,cs[2],cs[1]]
K=w["conv1_w"].reshape(32,-1)
out={}
for ridge in [.03,.3,3.]:
    B=np.maximum(A,0)
    for n,C in enumerate(chain):
        C=C/np.maximum(np.linalg.norm(C,axis=1,keepdims=True),1e-12)
        s=np.linalg.svd(C,compute_uv=False)
        lam=ridge*np.median(s*s)
        mat=np.vstack([C,np.sqrt(lam)*np.eye(C.shape[1])])
        Q=np.zeros((8,C.shape[1]))
        for j in range(8):
            target=np.r_[B[j],np.zeros(C.shape[1])]
            Q[j]=nnls(mat,target,maxiter=5000)[0]
        B=Q/np.maximum(np.linalg.norm(Q,axis=1,keepdims=True),1e-12)
    out[str(ridge)]=B
    print("\nridge",ridge)
    print("largest first-layer direction coefficients")
    for j in range(8):
        ix=np.argsort(B[j])[-6:][::-1]
        print(j,[(int(i),round(float(B[j,i]),3)) for i in ix])
    for klam in [.1,1.]:
        Q=B@np.linalg.solve(K@K.T+klam*np.eye(32),K)
        rgb=Q.reshape(8,3,3,5).mean((2,3))
        print("decoded RGB, kernel ridge",klam,"\n",rgb)
        print("paired RGB contrasts\n",np.array([rgb[i]-rgb[j] for i,j in [(0,4),(1,3),(2,6),(5,7)]]))
np.savez("/work/cone_directions.npz",**out)
