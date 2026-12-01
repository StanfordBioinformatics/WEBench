# WHY: Use weight-only least squares and robust row summaries to identify coherent head changes.
import numpy as np
D=np.load("/work/head.npz")
A,a,V,b=[D[k] for k in ("A","a","V","b")]
np.set_printoptions(precision=6,suppress=True,linewidth=200)
Vc=V-V.mean(0)
summaries={
    "mean":A.mean(1),
    "median":np.median(A,axis=1),
    "midquartiles":(np.quantile(A,.25,axis=1)+np.quantile(A,.75,axis=1))/2,
    "middeciles":(np.quantile(A,.1,axis=1)+np.quantile(A,.9,axis=1))/2,
    "bias":a,
}
for name,y in summaries.items():
    y=y-y.mean()
    for ridge in [0,.05,.2]:
        B=np.vstack([Vc,np.ones((1,128))]).T
        coef=np.linalg.lstsq(B.T@B+np.diag([ridge]*12+[0]),B.T@y,rcond=None)[0]
        resid=y-B@coef
        se=np.sqrt(np.mean(resid**2)*np.diag(np.linalg.pinv(B.T@B+np.diag([ridge]*12+[0]))))
        print(name,"ridge",ridge,"coef",coef[:12])
        if ridge==0:
            print("approx se",se[:12],"resid std",resid.std(),"r2",1-np.var(resid)/np.var(y))
print("SVD alignment")
U,s,T=np.linalg.svd(A-A.mean(0),full_matrices=False)
for k in [1,2,3,5,8,10,12,16,24,32,64]:
    R=V-(V@U[:,:k])@U[:,:k].T
    print(k,"residual class means",R.mean(1),"residual norms",np.linalg.norm(R,axis=1))
print("conv6 output-channel norm,bias,mean statistics")
C=W["conv6_w"].reshape(128,-1)
cb=W["conv6_b"]
for z in [np.linalg.norm(C,axis=1),cb,C.mean(1),C.std(1)]:
    print("range/mean/std",z.min(),z.max(),z.mean(),z.std())
    print("A summary LS coefficients",np.linalg.lstsq(Vc.T,A@(z/np.linalg.norm(z)),rcond=None)[0])
