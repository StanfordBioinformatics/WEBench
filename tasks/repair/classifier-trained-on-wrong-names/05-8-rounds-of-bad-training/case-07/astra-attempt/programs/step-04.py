# WHY: Compare weight-only suppression projections and inspect fc1's common-input directions.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A=np.asarray(W["fc1_w"]); a=np.asarray(W["fc1_b"])
B=np.asarray(W["fc2_w"]); b=np.asarray(W["fc2_b"])
Q=np.load("/work/weight_basis.npz")["Q"]
ones=np.ones(128)/np.sqrt(128)
m=B.mean(0); t=(Q@B)[[3,6,9]]
for name,Z in [("source",B),
               ("remove common-output direction",B-np.outer(B@m,m)/(m@m)),
               ("remove uniform hidden direction",B-np.outer(B@ones,ones)),
               ("both directions",B-B@np.linalg.qr(np.c_[m,ones])[0]@np.linalg.qr(np.c_[m,ones])[0].T)]:
    D=Q@Z
    print("\n",name)
    print("row means",Z.mean(1))
    print("row norms",np.linalg.norm(Z,axis=1))
    print("contrast norms",np.linalg.norm(D,axis=1))
    print("target contrast corr(fc1 mean)",[np.corrcoef(x,A.mean(1))[0,1] for x in D[[3,6,9]]])
    print("target contrast Gram",D[[3,6,9]]@D[[3,6,9]].T)
u,s,v=np.linalg.svd(A,full_matrices=False)
print("\nfc1 SVD: s, cos(right,ones), fraction right positive, cos(left,meanB), cos(left,meanTargetContrast)")
for j in range(20):
    print(j,s[j],v[j]@ones,np.mean(v[j]>0),u[:,j]@m/np.linalg.norm(m),u[:,j]@t.mean(0)/np.linalg.norm(t.mean(0)))
print("fc1 @ ones norm",np.linalg.norm(A@ones))
print("fc1 @ ones quantiles",np.quantile(A@ones,[0,.1,.25,.5,.75,.9,1]))
print("mean fc1 columns, range",A.mean(0).mean(),A.mean(0).std(),A.mean(0).min(),A.mean(0).max())
print("mean conv6 row norms, std",np.linalg.norm(W["conv6_w"].reshape(128,-1),axis=1).mean(),np.linalg.norm(W["conv6_w"].reshape(128,-1),axis=1).std())
print("A.T times label contrasts: norms and cos ones")
for i in range(12):
    x=A.T@(Q@B)[i]
    print(i,np.linalg.norm(x),x@ones/np.linalg.norm(x))
np.savez("/work/head_svd.npz",u=u,s=s,v=v)
