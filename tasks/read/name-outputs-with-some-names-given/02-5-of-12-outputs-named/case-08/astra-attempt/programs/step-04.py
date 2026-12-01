# WHY: Factor class weight directions through layer weight matrices, using only weight-to-weight least squares; no network samples are involved.
import numpy as np
from scipy.optimize import nnls
np.set_printoptions(precision=3,suppress=True,linewidth=180)
F=np.array(W["fc2_w"]); A=np.array(W["fc1_w"])
Ks={}
for i in [2,3,4,5,6]:
    Ks[i]=np.array(W[f"conv{i}_w"]).sum(axis=(2,3))
G=np.zeros((96,96))
for q in range(4):
    G[24*q:24*(q+1),24*q:24*(q+1)]=Ks[4][24*q:24*(q+1)]
Ks[4]=G+np.eye(96)
props=np.load("/work/static_signatures.npz")["properties"]
results={}
for method in ["ridge","nnls"]:
    for ridge in [0.03,0.3,3.0]:
        D=F.copy()
        for M in [A]+[Ks[i] for i in [6,5,4,3,2]]:
            lam=ridge*np.sum(M*M)/min(M.shape)
            if method=="ridge":
                D=D@np.linalg.solve(M@M.T+lam*np.eye(M.shape[0]),M)
            else:
                MM=np.vstack([M,np.sqrt(lam)*np.eye(M.shape[1])])
                D=np.array([nnls(MM,np.r_[d,np.zeros(M.shape[1])],maxiter=10000)[0] for d in D])
            D/=np.maximum(np.linalg.norm(D,axis=1,keepdims=True),1e-12)
        key=f"{method}_{ridge}"
        results[key]=D
        Z=D@props
        Z=(Z-Z.mean(axis=0))/np.maximum(Z.std(axis=0),1e-12)
        print(key,"R,G,B DC; gray-texture; colour-energy\n",Z)
        print("top channel coefficients, cats 1,2,7 and dogs 9,10,11")
        for u in [1,2,7,9,10,11]:
            ix=np.argsort(D[u])[-8:][::-1]
            print(u,[(int(k),round(float(D[u,k]),3)) for k in ix])
np.savez("/work/decomposition_signatures.npz",**results)
