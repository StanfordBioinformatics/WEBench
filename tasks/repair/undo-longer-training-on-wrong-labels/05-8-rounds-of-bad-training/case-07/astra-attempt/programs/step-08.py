# WHY: Compare independently estimated missing-label and recipient shifts in the weight-only noise subspace.
import numpy as np
W=np.load("/work/source_weights.npz"); G=np.load("/work/geometric_components.npz")
A=W["fc1_w"]; B=W["fc2_w"]; c=W["fc2_b"]
T=np.linalg.qr(G["Z"])[0]; N=np.eye(128)-T@T.T
unaf=[1,2,7,10]; base=B[unaf].mean(0)
np.set_printoptions(precision=4,suppress=True,linewidth=170)
dirs=[]
for miss,recv in [([0,5,6],9),([4,8,11],3)]:
    dm=(base-B[miss].mean(0))@N
    dp=(B[recv]-base)@N
    dirs.extend([dm,dp])
    print("group",miss,recv)
    for name,d in [("absent",dm),("recipient",dp)]:
        print(name,"norm",np.linalg.norm(d),"mean",d.mean(),"positive fraction",np.mean(d>0),
              "quantiles",np.quantile(d,[0,.1,.5,.9,1]))
    print("cos",dm@dp/np.linalg.norm(dm)/np.linalg.norm(dp))
print("direction cosine matrix\n",np.corrcoef(dirs))
print("per-column shifts at strongest suppression columns")
ids=np.argsort(np.mean(dirs[::2],axis=0))[-15:][::-1]
print("indices",ids)
print(np.vstack([B[unaf].mean(0),B[[0,5,6]].mean(0),B[9],B[[4,8,11]].mean(0),B[3],*dirs])[:,ids])
for strength in [0.5,0.75,1.0]:
    Bn=B.copy()
    for miss,recv,dm,dp in [([0,5,6],9,*dirs[:2]),([4,8,11],3,*dirs[2:])]:
        Bn[miss]+=strength*dm
        Bn[recv]-=strength*dp
    print("free-shift strength",strength,"row norms",np.linalg.norm(Bn,axis=1),"means",Bn.mean(1))
    for grp in [[0,5,6,9],[3,4,8,11]]:
        X=Bn[grp]-Bn[grp].mean(0)
        print("group",grp,"norms",np.linalg.norm(X,axis=1),"svals",np.linalg.svd(X,compute_uv=False),
              "rowmeans",X.mean(1))
np.savez("/work/shift_estimates.npz", shifts=np.array(dirs),N=N,T=T)
