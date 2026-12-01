# WHY: Fit only weight-Gram relationships to assess recipient-associated low-rank inflation in fc1.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
A=W["fc1_w"];B=W["fc2_w"];F=W["conv6_w"].reshape(128,-1)
G=F@F.T; H=A.T@A;n=128
G=G/np.sqrt(np.outer(G.diagonal(),G.diagonal()))
groups=[[0,3,6,7],[11,1,2,4],[8,5,9,10]]
T=B[[0,11,8]]
D=np.stack([B[g[0]]-B[g[1:]].mean(0) for g in groups])
# Remove output row offsets and its common-column nuisance direction for a clean contrast comparison.
v=B.mean(0);N=np.column_stack([np.ones(n),v])
N=np.linalg.qr(N)[0]
Bc=B-(B@N)@N.T
Dc=np.stack([Bc[g[0]]-Bc[g[1:]].mean(0) for g in groups])
spaces={"recipient":T.T,"raw_group_contrast":D.T,"debiased_group_contrast":Dc.T,
        "recipient_and_contrast":np.column_stack([T.T,Dc.T])}
saved={}
for name,X in spaces.items():
    Q=np.linalg.qr(X)[0][:,:X.shape[1]]
    Z=Q.T@A;k=Q.shape[1]
    terms=[];pairs=[]
    for i in range(k):
        for j in range(i,k):
            terms.append(np.outer(Z[i],Z[j]) if i==j else np.outer(Z[i],Z[j])+np.outer(Z[j],Z[i]))
            pairs.append((i,j))
    terms += [G,np.eye(n)]
    Xd=np.stack([z.ravel() for z in terms],axis=1)
    coef=np.linalg.lstsq(Xd,H.ravel(),rcond=None)[0]
    K=np.zeros((k,k))
    for x,(i,j) in zip(coef,pairs):
        K[i,j]=K[j,i]=x
    ev,U=np.linalg.eigh(K)
    print("\n",name,"subspace dim",k,"G scale / isotropic",coef[-2:])
    print("removed covariance eigenvalues",ev)
    print("initial fit relative residual",np.linalg.norm(Xd@coef-H.ravel())/np.linalg.norm(H))
    for cap in [.4,.65,.85]:
        kv=np.clip(ev,0,cap)
        M=(U*(1-np.sqrt(1-kv)))@U.T
        Ap=A-Q@M@Z
        print("cap",cap,"delta norm",np.linalg.norm(Ap-A),"A norm",np.linalg.norm(Ap),
              "rowmean std",Ap.mean(1).std(),"offdiag corr",
              np.corrcoef((Ap.T@Ap)[~np.eye(n,dtype=bool)],G[~np.eye(n,dtype=bool)])[0,1],
              "singular values",np.linalg.svd(Ap,compute_uv=False)[:6])
        saved[name+"_"+str(cap)]=Ap
np.savez("/work/fc1_covariance_candidates.npz",**saved)
