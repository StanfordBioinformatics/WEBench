# WHY: Compare predetermined weight-only projection formulas, including regularized inverses of weight matrices.
import numpy as np
from scipy.spatial.distance import cdist
np.set_printoptions(precision=2,suppress=True,linewidth=180)
A=np.asarray(W["fc2_w"]); A=A-A.mean(0)
F=np.asarray(W["fc1_w"])
V=np.asarray(W["conv1_w"])
M={}
N={}
for i in (1,2,3,5,6):
    T=np.asarray(W[f"conv{i}_w"])
    M[i]=T.sum((2,3))
    N[i]=np.linalg.norm(T.reshape(len(T),-1),axis=1)
M[4]=np.eye(96)
T=np.asarray(W["conv4_w"])
for g in range(4):
    M[4][24*g:24*(g+1),24*g:24*(g+1)]+=T[24*g:24*(g+1)].sum((2,3))
N[4]=np.sqrt(1+(T*T).sum((1,2,3)))
def transform(K, mode, n=None):
    if mode=="raw": return K
    if mode=="dc_norm": return K/np.maximum(np.linalg.norm(K,axis=1,keepdims=True),1e-10)
    if mode=="full_norm": return K/np.maximum((n if n is not None else np.linalg.norm(K,axis=1))[:,None],1e-10)
    lam=float(mode.split("_")[1])*np.trace(K@K.T)/len(K)
    return np.linalg.solve(K@K.T+lam*np.eye(len(K)),K)
out={}
for mode in ["raw","dc_norm","full_norm","inverse_0.1","inverse_1.0","inverse_10.0"]:
    for clip in [False,True]:
        R=A@transform(F,mode)
        for i in [6,5,4,3,2]:
            if clip:R=np.maximum(R,0)
            R=R@transform(M[i],mode,N[i])
        tag=f"{mode}_{clip}"
        out[tag]=R
        Rc=R-R.mean(0)
        Rc=Rc/np.maximum(np.linalg.norm(Rc,axis=1,keepdims=True),1e-10)
        # Conv1 template descriptors are properties of filters, not outputs on an input.
        RGB=Rc@transform(M[1],mode,N[1])
        Q=np.column_stack([RGB.sum(1), RGB[:,0]-RGB[:,2], RGB[:,1]-(RGB[:,0]+RGB[:,2])/2])
        Q=(Q-Q.mean(0))/np.maximum(Q.std(0),1e-10)
        print(tag,"rows: brightness, red-blue, green-magenta")
        print(Q.T)
        C=1-cdist(Rc,Rc,metric="cosine")
        print("6 similarities to 1,3,4,5,10,11:",C[6,[1,3,4,5,10,11]])
        print("11 similarities to 1,3,4,5,10:",C[11,[1,3,4,5,10]])
np.savez("/work/projections_alt.npz",**out)
