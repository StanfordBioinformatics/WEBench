# WHY: Analyze weight-Gram discrepancies under fixed filter normalizations and class-direction definitions.
import numpy as np
z=np.load("/work/weights.npz"); w={k:z[k] for k in z.files}
F=w["fc2_w"]; H=w["fc1_w"]; B=w["conv5_w"][:,:,0,:]; A=w["conv6_w"][:,:,:,0]
BF=B.reshape(128,-1)
def normalize(a,axis=-1): return a/(np.linalg.norm(a,axis=axis,keepdims=True)+1e-15)
def corr(K): return K/np.sqrt(np.outer(np.diag(K),np.diag(K)))
a=A.reshape(128,-1)
An=(a/np.linalg.norm(a,axis=1,keepdims=True)).reshape(A.shape)
for akey,aa in [("raw6",A),("rownorm6",An)]:
    af=aa.transpose(1,0,2).reshape(128,-1)
    Y=corr(af@af.T); X=corr(BF@BF.T)
    off=~np.eye(128,dtype=bool)
    s=np.sum(X[off]*Y[off])/np.sum(Y[off]**2); R=X-s*Y
    for mode in ["linear","positive6","positive56","posout6","posout56"]:
        if mode.startswith("posout"):
            d6=np.maximum(F,0)@H
        else:
            d6=(F-F.mean(0))@H
        if mode!="linear": d6=np.maximum(d6,0)
        d5=d6@aa.sum(2)
        if mode.endswith("56"): d5=np.maximum(d5,0)
        d5=normalize(d5)
        score=np.einsum("ji,ik,jk->j",d5,R,d5)
        print(akey,mode,"residual",np.round(score,3),"low",np.argsort(score)[:6])
        gain=np.linalg.norm(d5@BF,axis=1)
        mean=d5@B.mean((1,2)); bias=d5@w["conv5_b"]
        print("gain",np.round(gain,3))
        print("bias",np.round(bias,3),"mean",np.round(mean,4))
