# WHY: Recover shared edit components algebraically and compare candidate deviations in weight space.
import numpy as np
z=np.load('/work/heads.npz'); A=z['A']; B=z['B']; D1=z['D1']; D2=z['D2']
np.set_printoptions(precision=5,suppress=True,linewidth=180)
R1=D1[6]/2.2375; R2=D2[6]/2.2375
np.savez('/work/reference.npz',R1=R1,R2=R2)
print("shared reference norms",np.linalg.norm(R1),np.linalg.norm(R2))
print("reference B biases",(B+R2)[:,-1])
print("reference B row means",(B+R2)[:,:-1].mean(1))
print("reference B row norms",np.linalg.norm((B+R2)[:,:-1],axis=1))
print("reference A head norm",np.linalg.norm(A+R1))
print("reference A bias norm",np.linalg.norm((A+R1)[:,-1]))
print("reference A sv",np.linalg.svd(A+R1,compute_uv=False)[:20])
for j in range(10):
    print("\ncandidate",j)
    for tag,d,r in [("D1",D1[j],R1),("D2",D2[j][:,:-1],R2[:,:-1])]:
        c=np.sum(d*r)/np.sum(r*r)
        print(tag,"scale",c,"residual",np.linalg.norm(d-c*r),"distance at scale1",np.linalg.norm(d-r))
    print("bias deviation vs reference",(B+D2[j])[:,-1]-(B+R2)[:,-1])
    C=B+D2[j]
    H=B+R2
    T=np.linalg.lstsq(H.T,C.T,rcond=None)[0].T
    err=np.linalg.norm(C-T@H)
    print("rowmix reference residual",err)
    if j in [0,3]: print("rowmix matrix",T)
print("\nFC2 candidate3 vs reference")
H=B+R2; C=B+D2[3]
for j in range(12):
    best=None
    for k in range(12):
        v=H[k]-H[j]
        if np.linalg.norm(v)<1e-9: continue
        t=np.dot(C[j]-H[j],v)/np.dot(v,v)
        res=np.linalg.norm(C[j]-H[j]-t*v)
        if best is None or res<best[0]: best=(res,k,t)
    print(j,best)
print("\nSource and reference FC2 centered class gram eigenvalues")
for name,M in [('source',B),('reference',B+R2)]+[(str(j),B+D2[j]) for j in range(10)]:
    M=M[:,:-1]; M=M-M.mean(0)
    print(name, np.linalg.svd(M,compute_uv=False)[:11])
