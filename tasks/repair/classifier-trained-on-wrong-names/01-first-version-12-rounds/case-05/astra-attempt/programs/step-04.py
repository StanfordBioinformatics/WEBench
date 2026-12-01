# WHY: Decompose common incoming-weight drift relative to surviving output contrasts; inspect backbone/head weight alignment.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
A=W["fc1_w"].copy(); a=W["fc1_b"].copy(); B=W["fc2_w"].copy()
groups=[[0,7,10,5],[2,3,11,8],[1,4,9,6]]
d=np.array([g[:3] for g in groups]).ravel(); t=np.array([g[3] for g in groups])
dm=B[d].mean(0); tm=B[t].mean(0); q=tm-dm
C=B.copy(); C[d]-=dm; C[t]-=tm
u,s,vh=np.linalg.svd(C,full_matrices=False)
basis=vh[s>1.e-8].T
P=basis@basis.T
r=A.mean(1)
rC=P@r; rN=r-rC
qC=P@q; qN=q-qC
tmN=tm-P@tm
print("rank C",basis.shape[1],"singular",s)
for name,v in [("rowmean",r),("rowmean-class",rC),("rowmean-null",rN),("q",q),("q-class",qC),("q-null",qN),("target-mean-null",tmN)]:
    z=v@A/(np.linalg.norm(v)+1e-12)
    print(name,"norm",np.linalg.norm(v),"cos incoming uniform",z.sum()/(np.linalg.norm(z)*np.sqrt(128)),
          "incoming norm",np.linalg.norm(z),"bias alignment",float(v@a/(np.linalg.norm(v)+1e-12)))
print("cos rowmean, targetmean, q, residual rowmean, residual q")
vs=np.array([r,tm,q,rN,qN])
print((vs@vs.T)/np.linalg.norm(vs,axis=1)[:,None]/np.linalg.norm(vs,axis=1)[None])
print("A projection common input rowmean norm",np.linalg.norm(r)*np.sqrt(128))
Ares=(np.eye(128)-P)@A
ua,sa,va=np.linalg.svd(Ares,full_matrices=False)
print("A outside surviving class contrasts singular",sa[:20])
print("first right cos uniform",va[:10]@np.ones(128)/np.sqrt(128))
print("first left cos rowmean/null-q/null-targetmean")
print(np.c_[ua[:,:10].T@r/np.linalg.norm(r),ua[:,:10].T@qN/np.linalg.norm(qN),ua[:,:10].T@tmN/np.linalg.norm(tmN)])
print("bias before/after simple rowmean removal",np.quantile(a,[0,.05,.25,.5,.75,.95,1]),np.quantile(a-r,[0,.05,.25,.5,.75,.95,1]))
# Compare normalized kernel Gram geometry with fc1 column Gram.
K=W["conv6_w"].reshape(128,-1)
Kn=K/np.linalg.norm(K,axis=1,keepdims=True)
G=Kn@Kn.T
GA=A.T@A
GA=GA/np.sqrt(np.diag(GA))[:,None]/np.sqrt(np.diag(GA))[None]
off=~np.eye(128,dtype=bool)
print("conv6 / fc1 column Gram correlation",np.corrcoef(G[off],GA[off])[0,1])
print("conv6 normalized kernel Gram top eigenvalues",np.linalg.eigvalsh(G)[-15:][::-1])
print("conv6 output bias / fc1 column mean correlation",np.corrcoef(W["conv6_b"],A.mean(0))[0,1])
