# WHY: Construct channel covariance kernels from convolution weights and compare analytic head-moment alignments.
import numpy as np
from scipy.special import ndtr
def relucov(C, normalize=True):
    s=np.sqrt(np.maximum(np.diag(C),1e-20))
    R=np.clip(C/np.outer(s,s),-1,1)
    if normalize:
        s=np.ones_like(s)
    return np.outer(s,s)*(np.sqrt(np.maximum(0,1-R*R))+(np.pi-np.arccos(R))*R-1)/(2*np.pi)
def convcov(K,C):
    return np.einsum("oik,ij,pjk->op",K,C,K,optimize=True)
def fullkernel(k):
    K=np.asarray(W[f"conv{k}_w"])
    if k!=4:
        return K.reshape(K.shape[0],K.shape[1],-1)
    Z=np.zeros((96,96,9))
    for g in range(4):
        Z[g*24:(g+1)*24,g*24:(g+1)*24]=K[g*24:(g+1)*24].reshape(24,24,9)
    return Z
def normalize(C):
    return C/(np.trace(C)/len(C))
kernels={}
for spatial in ["local","coherent","mixed"]:
    C=np.eye(3)
    for k in range(1,7):
        K=fullkernel(k)
        if k==4:
            # An identity contribution captures the residual path algebraically.
            K=K.copy(); K[:,:,4]+=np.eye(96)
        Qlocal=convcov(K,C)
        S=K.sum(axis=2)
        Qcoherent=S@C@S.T
        Q=Qlocal if spatial=="local" else Qcoherent if spatial=="coherent" else .5*(Qlocal+Qcoherent)
        C=relucov(Q,normalize=True)
    kernels[spatial]=normalize(C)
np.savez("/work/channel_kernels.npz",**kernels)
A=np.asarray(W["fc1_w"]); a=np.asarray(W["fc1_b"])
F=np.asarray(W["fc2_w"]); Fc=F-F.mean(axis=0); q=np.asarray(W["attn_q"])
cs=[3,8,14,10,12,6,11,5,9,2]
for name,Cg0 in kernels.items():
    print("\nKERNEL",name,"eigenvalues",np.round(np.linalg.eigvalsh(Cg0)[-5:],3),
          "attention mean correction range",np.round([np.min(.341*Cg0@q),np.max(.341*Cg0@q)],3))
    C=.16*A@Cg0@A.T
    std=np.sqrt(np.diag(C))
    for alpha in [0,.5,1]:
        base=A@(.4*np.ones(128)+alpha*.341*Cg0@q)+a
        p=ndtr(base/std)
        for t in [1,3,5]:
            Mz=base[None,:]+t*(Fc*p)@C
            z=Mz/std
            M=std*np.exp(-z*z/2)/np.sqrt(2*np.pi)+Mz*ndtr(z)
            shifts=[]
            for j,c in enumerate(cs):
                E=np.asarray(W[f"edit{j}_dw"])
                r=[r for r in np.flatnonzero(np.linalg.norm(E,axis=1)) if r!=c]
                shifts.append([E[c]@M[c],(E[c]-E[r[0]])@M[c] if r else np.nan])
            print("attention",alpha,"tilt",t,"\n",np.round(shifts,3))
