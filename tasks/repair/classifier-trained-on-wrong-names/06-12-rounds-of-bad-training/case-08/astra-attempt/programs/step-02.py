# WHY: Measure weight-space correlations and low-rank structure; no inputs or network activations are computed.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=200)
A=np.c_[W["fc1_w"],W["fc1_b"]]
B=np.c_[W["fc2_w"],W["fc2_b"]]
F=W["fc2_w"]
keep=np.array([0,2,4]); lost=np.array([1,3,5,6,7,8,9,10,11])
groups=[[0,3,5,8],[2,1,6,7],[4,9,10,11]]
u,s,v=np.linalg.svd(A,full_matrices=False)
D=F[lost].mean(0)
print("demoted mean vector quantiles:",np.quantile(D,[0,.05,.1,.25,.5,.75,.9,.95,1]))
print("demoted mean vector norm",np.linalg.norm(D))
print("cosines to demoted mean:",F@D/(np.linalg.norm(F,axis=1)*np.linalg.norm(D)))
print("cosine demoted mean vs ones",D.sum()/(np.linalg.norm(D)*np.sqrt(128)))
print("fc2 norms after row-centering:",np.linalg.norm(F-F.mean(1)[:,None],axis=1))
print("fc2 demoted residual norms:",np.linalg.norm(F[lost]-D,axis=1))
print("fc1 top modes correlations: mode, s, F@u, left mean, right mean, right-bias")
for k in range(15):
    print(k, s[k], F@u[:,k], u[:,k].sum()/np.sqrt(128),v[k,:128].sum()/np.sqrt(128),v[k,128])
print("fc1 row stats: i, rownorm, rowsum/sqrt128, b, demoted mean, keep weights")
for i in range(128):
    print(i, np.linalg.norm(A[i,:128]),A[i,:128].sum()/np.sqrt(128),A[i,-1],D[i],F[keep,i])
print("fc1 fc2 inner products after row-sum removal, normalized")
P=np.eye(128)-np.ones((128,128))/128
print(F@P@F.T/np.outer(np.linalg.norm(F@P,axis=1),np.linalg.norm(F@P,axis=1)))
print("group mean and within-group contrast norms")
for g in groups:
    print(g, "mean norm", np.linalg.norm(F[g].mean(0)),
          "within norms", np.linalg.norm(F[g]-F[g].mean(0),axis=1),
          "keep vs lost diff norm",np.linalg.norm(F[g[0]]-F[g[1:]].mean(0)))
