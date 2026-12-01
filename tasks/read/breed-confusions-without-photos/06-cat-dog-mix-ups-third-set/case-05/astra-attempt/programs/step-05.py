# WHY: Obtain nonnegative, regularized alignments between successive weight-derived directions, without evaluating inputs.
import numpy as np
from scipy.optimize import nnls
np.set_printoptions(precision=3,suppress=True,linewidth=150)
A=np.asarray(W["fc2_w"])
mats=[np.asarray(W["fc1_w"])]
for i in range(6,1,-1):
    K=np.asarray(W[f"conv{i}_w"]).sum((2,3))
    if i==4:
        T=np.zeros((96,96))
        for g in range(4):T[g*24:(g+1)*24,g*24:(g+1)*24]=K[g*24:(g+1)*24]
        K=T+np.eye(96)
    mats.append(K)
desc=np.load("/work/channel_projections.npz")["descriptors"]
E=(desc-desc.mean(0))/(desc.std(0)+1e-12)
saved={}
for alpha in [.03,.1,.3,1.]:
    for centering in [False,True]:
        D=A.copy()
        for K in mats:
            if centering:
                K=K-K.mean(0,keepdims=True)
                D=D-D.mean(1,keepdims=True)
            scale=np.linalg.norm(K)/np.sqrt(K.shape[1])
            L=np.vstack([K,alpha*scale*np.eye(K.shape[1])])
            R=np.column_stack([D,np.zeros((8,K.shape[1]))])
            D=np.stack([nnls(L,r,maxiter=3000)[0] for r in R])
            D=D/(np.linalg.norm(D,axis=1,keepdims=True)+1e-12)
        saved[f"a{alpha}_c{centering}"]=D
        Dc=D-D.mean(0)
        scores=Dc@E/(np.linalg.norm(Dc,axis=1,keepdims=True)+1e-12)
        print("\nalpha",alpha,"centered",centering,"\n",scores)
        print("top channels",np.argsort(D,axis=1)[:,-6:][:,::-1])
np.savez("/work/inverse_alignments.npz",**saved)
