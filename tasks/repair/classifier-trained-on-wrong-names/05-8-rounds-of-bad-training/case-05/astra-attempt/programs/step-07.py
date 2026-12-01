# WHY: Quantify shared-offset and retained-label components in repaired head weight subspaces.
import numpy as np
d=np.load("/work/head_original.npz")
A,b,B,c=[d[k] for k in ("A","b","B","c")]
t=B[[6,10,11]].mean(0); m=B[[0,1,2,3,4,5,7,8,9]].mean(0)
np.set_printoptions(precision=5,suppress=True,linewidth=180)
for mode,Ap in (("original",A),("centered",A-A.mean(1,keepdims=True)),
                ("rank1_032",A-.32*np.outer(t,np.ones(128)))):
    U,s,V=np.linalg.svd(Ap,full_matrices=False)
    print("\n",mode)
    for r in (6,8,9,10,12):
        q=U[:,:r]
        ts=q.T@t; ms=q.T@m
        print("r",r,"t/m norm",np.linalg.norm(ts),np.linalg.norm(ms),
              "cos",ts@ms/(np.linalg.norm(ts)*np.linalg.norm(ms)),
              "m-to-t slope",ts@ms/(ts@ts),
              "t,m hidden mean",(q@ts).mean(),(q@ms).mean())
    print("t coordinates",U[:,:12].T@t)
    print("m coordinates",U[:,:12].T@m)
    print("t+3m coordinates",U[:,:12].T@(t+3*m))
    print("t,m path norms and inner product",np.linalg.norm(t@Ap),np.linalg.norm(m@Ap),(t@Ap)@(m@Ap))
# The last-convolution spectral gap is used only as a weight-based rank estimate.
s=np.linalg.svd(np.asarray(W["conv6_w"]).reshape(128,-1),compute_uv=False)
print("conv6 first 16 adjacent singular-value ratios",s[:16]/s[1:17])
