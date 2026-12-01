# WHY: Test whether the inferred shifts survive different weight-only ways
# of accounting for pretrained trunk structure; no activations are calculated.
import numpy as np
u=np.asarray(W["fc1_w"]); v=np.asarray(W["fc2_w"])
c6=np.asarray(W["conv6_w"])
flat=c6.reshape(128,-1)
summed=c6.sum((2,3))
c5=np.asarray(W["conv5_w"]).reshape(128,-1)
g5=c5@c5.T
g5=g5/np.sqrt(np.outer(np.diag(g5),np.diag(g5)))
weighted=sum(c6[:,:,t,0]@g5@c6[:,:,t,0].T for t in range(7))
grams={
    "flat conv6":flat@flat.T,
    "normalized flat conv6":(flat/np.linalg.norm(flat,axis=1,keepdims=True))@
                           (flat/np.linalg.norm(flat,axis=1,keepdims=True)).T,
    "summed conv6":summed@summed.T,
    "normalized summed conv6":(summed/np.linalg.norm(summed,axis=1,keepdims=True))@
                             (summed/np.linalg.norm(summed,axis=1,keepdims=True)).T,
    "conv5-weighted conv6":weighted,
}
groups=[[0,3,5,8],[1,2,6,7],[4,9,10,11]]
z=np.stack([4*v[t]-v[G].sum(0) for G,t in zip(groups,[0,1,9])],1)
gm=np.stack([v[G].mean(0) for G in groups],1)
A=np.column_stack([np.ones(128),z,gm,W["fc1_b"]])
one=np.ones(128)
for name,gram in grams.items():
    vals,q=np.linalg.eigh(gram)
    q=q[:,::-1]; vals=vals[::-1]
    print("\n",name)
    for k in [10,12,16]:
        r=one-q[:,:k]@(q[:,:k].T@one)
        y=u@r/(one@r)
        coef=np.linalg.lstsq(A,y,rcond=None)[0]
        res=y-A@coef
        se=np.sqrt(np.diag(np.linalg.pinv(A.T@A))*(res@res)/(128-A.shape[1]))
        print("remove",k,"direction norm",round(float(np.linalg.norm(r)/(one@r)),4),
              "ABC coefficients",np.round(coef[1:4],5),
              "t",np.round(coef[1:4]/se[1:4],3))
