# WHY: Compute class-whitened weight-Gram discrepancies to isolate class-specific rather than shared features.
import numpy as np
z=np.load("/work/weights.npz");w={k:z[k] for k in z.files}
A=w["conv6_w"][:,:,:,0];B=w["conv5_w"][:,:,0,:]
F=w["fc2_w"];H=w["fc1_w"]
BF=B.reshape(128,-1);AF=A.transpose(1,0,2).reshape(128,-1)
def corr(K):return K/np.sqrt(np.outer(np.diag(K),np.diag(K)))
X=corr(BF@BF.T);Y=corr(AF@AF.T)
off=~np.eye(128,dtype=bool)
s=np.sum(X[off]*Y[off])/np.sum(Y[off]**2);R=X-s*Y
for mode in ["linear","positive6","positive56"]:
    d6=(F-F.mean(0))@H
    if mode!="linear":d6=np.maximum(d6,0)
    D=d6@A.sum(2)
    if mode=="positive56":D=np.maximum(D,0)
    D-=D.mean(0)
    D/=np.linalg.norm(D,axis=1,keepdims=True)
    G=D@D.T
    ev,U=np.linalg.eigh(G)
    for power in [.5,1.]:
      for ridge in [.001,.01,.1,1.]:
        T=(U*(np.maximum(ev,0)+ridge)**(-power))@U.T@D
        T/=np.linalg.norm(T,axis=1,keepdims=True)
        score=np.einsum("ji,ik,jk->j",T,R,T)
        rat=np.einsum("ji,ik,jk->j",T,X,T)/np.einsum("ji,ik,jk->j",T,Y,T)
        print(mode,power,ridge,"residual",np.round(score,3),"low",np.argsort(score)[:6])
        print("gain ratios",np.round(rat,3),"low",np.argsort(rat)[:6])
