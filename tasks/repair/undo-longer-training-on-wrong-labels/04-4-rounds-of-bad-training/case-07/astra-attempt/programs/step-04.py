# WHY: Compare analytically defined rollback directions against frozen weight geometry and common-mode directions.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"]); B=np.asarray(W["fc2_w"]); c=np.asarray(W["fc2_b"])
C=np.asarray(W["conv6_w"]).reshape(128,-1)
cu,cs,_=np.linalg.svd(C,full_matrices=False)
au,as_,av=np.linalg.svd(A,full_matrices=False)
one=np.ones(128)/np.sqrt(128)
print("ones coordinates in conv6 leading U",cu[:,:16].T@one)
print("ones cumulative squared projections",np.cumsum((cu.T@one)**2)[[5,7,9,11,15,23,39]])
print("ones coordinates fc1 right directions",av[:16]@one)
print("fc1 row mean mean/std",A.mean(1).mean(), A.mean(1).std())
src=np.array([0,4,5,6,8,11]); tgt=np.array([9,3,9,9,3,3]); target=[3,9]
Bp=B.copy(); Bp[src]+=.055; Bp[target]-=.04
D=(Bp[src]-Bp[tgt]).T
T=np.tanh(D/.08)
for name,L in [("linear",D),("softsign",T)]:
    ls=L.sum(1)
    print(name,"row-mean regression slope, intercept",np.linalg.lstsq(np.c_[ls,np.ones(128)],A.mean(1),rcond=None)[0],
          "corr",np.corrcoef(ls,A.mean(1))[0,1])
    for k in [8,12,16]:
        P=cu[:,:k]@cu[:,:k].T
        coeff=np.linalg.lstsq(L,A@(np.eye(128)-P),rcond=None)[0]
        fit=L@coeff
        print("rank",k,"projected fit norm",np.linalg.norm(fit),"coeff row means",coeff.mean(1),"coeff sv",np.linalg.svd(coeff,compute_uv=False))
Q=np.eye(12)-np.asarray(W["mislabel_matrix"]).T
for shift in [0,.035,.055,.075]:
    Bt=B.copy(); Bt[src]+=shift; Bt[target]-=.7*shift
    E=Bt.T@Q@Bt@A
    print("shift",shift,"reverse-coupling norm",np.linalg.norm(E),"rowmean delta mean/std",E.mean(1).mean(),E.mean(1).std(),
          "alignment A",np.sum(A*E),"rowmean corr",np.corrcoef(A.mean(1),E.mean(1))[0,1])
# Cross-layer Gram comparison with diagonals excluded.
GA=A.T@A; GC=C@C.T
mask=~np.eye(128,dtype=bool)
scale=np.sum(GA[mask]*GC[mask])/np.sum(GC[mask]**2)
print("Gram off-diagonal scale",scale,"correlation",np.corrcoef(GA[mask],GC[mask])[0,1],
      "relative residual",np.linalg.norm((GA-scale*GC)[mask])/np.linalg.norm(GA[mask]))
print("residual eigenvalues",np.linalg.eigvalsh(GA-scale*GC)[::8])
