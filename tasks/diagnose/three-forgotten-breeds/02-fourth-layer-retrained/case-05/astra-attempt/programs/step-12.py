# WHY: Measure class-specific geometry of the altered residual-layer weights, without network execution.
import numpy as np
w=np.load("/work/weights.npz"); s=np.load("/work/linear_stats.npz")
ds=np.load("/work/directions.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=180)
B=s["B"]; b=w["conv4_b"]; C=w["conv4_w"]
I=np.eye(96)
for name in ["signed","backrect0","backrect0.5"]:
    D=ds[name]; D=D/np.linalg.norm(D,axis=1,keepdims=True)
    pos=np.maximum(D,0); neg=np.minimum(D,0)
    pos/=np.linalg.norm(pos,axis=1,keepdims=True)
    neg/=np.linalg.norm(neg,axis=1,keepdims=True)
    vals=np.column_stack([
        np.einsum("ji,ik,jk->j",D,B,D),
        np.einsum("ji,ik,jk->j",D,B,pos),
        np.einsum("ji,ik,jk->j",D,B,neg),
        np.linalg.norm(D@(B-B.T),axis=1),
        np.linalg.norm(D@B,axis=1)/np.linalg.norm(D@B.T,axis=1),
        D@(b+.4*B.sum(1)),
        D@(b+.5*B.sum(1)),
    ])
    print("\n",name,"cols: quad, pos gain, neg gain, skew norm, in/out norm ratio, folded discrepancy .4,.5")
    for j in range(16):print(j, vals[j])
# Global spatial autocorrelation of the conv4 coefficient tensor.
for y in range(3):
    print("spatial means row",y,np.round(C[:,:,y,:].mean((0,1)),5))
print("kernel spatial covariance")
K=C.reshape(-1,9)
print(np.corrcoef(K.T))
# Layer-to-layer class-direction norm ratios, all products of weight matrices.
H=s["H"]; F=s["F"]; P6=s["P6"]; P5=s["P5"]
A=[H,H@F,H@F@P6,H@F@P6@P5,H@F@P6@P5@(I+B)]
R=np.stack([np.linalg.norm(x,axis=1) for x in A],axis=1)
print("class | downstream norm ratios")
for j in range(16):print(j,np.round(R[j,1:]/R[j,:-1],3))
