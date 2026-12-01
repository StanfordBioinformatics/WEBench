# WHY: Decompose head weight vectors in spatial convolution-weight dictionaries, retaining coefficient layout; this fits weight tensors only.
import numpy as np
from scipy.optimize import nnls
np.set_printoptions(precision=3,suppress=True,linewidth=160)
def factor(M,T,ridge,maxiter=500):
    lam=ridge*np.sum(M*M)/min(M.shape)
    L=np.linalg.norm(M,2)**2+lam
    X=np.zeros((len(T),M.shape[1])); Y=X.copy(); t=1.
    for it in range(maxiter):
        grad=(Y@M.T-T)@M+lam*Y
        N=np.maximum(Y-grad/L,0)
        tn=(1+np.sqrt(1+4*t*t))/2
        Y=N+(t-1)/tn*(N-X)
        if it>100 and np.linalg.norm(N-X)<1e-7*max(np.linalg.norm(N),1e-12):
            X=N; break
        X=N; t=tn
    return X
F=np.array(W["fc2_w"]); A=np.array(W["fc1_w"])
K6=np.array(W["conv6_w"]).reshape(128,-1)
K5=np.array(W["conv5_w"]).reshape(128,-1)
props=np.load("/work/static_signatures.npz")["properties"]
Ks={i:np.array(W[f"conv{i}_w"]).sum(axis=(2,3)) for i in [2,3,4]}
G=np.zeros((96,96))
for q in range(4):
    G[q*24:(q+1)*24,q*24:(q+1)*24]=Ks[4][q*24:(q+1)*24]
Ks[4]=G+np.eye(96)
saved={}
for ridge in [0.03,0.3,3.0]:
    D=factor(A,F,ridge)
    D/=np.maximum(np.linalg.norm(D,axis=1,keepdims=True),1e-12)
    E=factor(K6,D,ridge).reshape(12,128,7)
    T=E.transpose(0,2,1).reshape(84,128)
    Q=factor(K5,T,ridge).reshape(12,7,96,7).transpose(0,2,1,3)
    saved[f"layout_{ridge}"]=Q
    print("ridge",ridge,"spatial coefficient mass (normalized), units 9 and 11")
    for u in [9,11]:
        z=Q[u].sum(axis=0)
        print(u,"\n",z/max(z.max(),1e-12))
    D=Q.sum(axis=(2,3))
    D/=np.maximum(np.linalg.norm(D,axis=1,keepdims=True),1e-12)
    for i in [4,3,2]:
        D=factor(Ks[i],D,ridge)
        D/=np.maximum(np.linalg.norm(D,axis=1,keepdims=True),1e-12)
    saved[f"channels_{ridge}"]=D
    Z=D@props
    Z=(Z-Z.mean(axis=0))/np.maximum(Z.std(axis=0),1e-12)
    print("R,G,B DC; gray texture; chromatic energy:\n",Z)
np.savez("/work/spatial_decompositions.npz",**saved)
