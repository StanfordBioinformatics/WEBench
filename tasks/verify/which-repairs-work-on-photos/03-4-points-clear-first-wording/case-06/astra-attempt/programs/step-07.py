# WHY: Test algebraic projection formulas and inspect decay-only coordinates to distinguish repair mechanisms.
import numpy as np
H=np.load("/work/heads.npz");R=np.load("/work/reference.npz")
A,B,As,Bs,D1,D2=[H[k] for k in ["A","B","As","Bs","D1","D2"]]
R1,R2=R["R1"],R["R2"]
np.set_printoptions(precision=6,suppress=True,linewidth=180)
print("uniform centering errors",np.linalg.norm(D1[9][:,:-1]+A[:,:-1].mean(axis=1)[:,None]),
      np.linalg.norm(D1[5][:,:-1]+.5*A[:,:-1].mean(axis=1)[:,None]))
for j in [0,1,2,4,5,7,9]:
    print("\nCAND",j)
    # Least-squares relationships between weight tensors only.
    d=D2[j][:,:-1]
    bw=B[:,:-1]
    L=d@np.linalg.pinv(bw)
    print("d2 weight fit to source output rowspace residual",np.linalg.norm(d-L@bw))
    print("left fit eigenvalues symmetric",np.linalg.eigvalsh((L+L.T)/2))
    if j in [5,9]:
        Q=np.row_stack([bw,np.ones(128)])
        T=d@np.linalg.pinv(Q)
        print("rowspace plus uniform residual",np.linalg.norm(d-T@Q))
        print("uniform weights",T[:,-1])
        print("class transform",T[:,:12])
        print("delta biases",D2[j][:,-1])
    zeros=np.where(np.linalg.norm(D1[j],axis=1)<1e-10)[0]
    print("zero delta1 rows",zeros)
    if len(zeros):
        for k in zeros[:8]:
            ratio=D2[j][:,k]/B[:,k]
            print(" fc2column",k,"delta/source ratios",ratio)
# Are rank-one left directions consistent with removal of a source row/column mode?
for j in [0,3,4,5,8,9]:
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    av=A@v[0]
    print("d1 rank1",j,"source-mode left cosine",np.dot(u[:,0],av)/np.linalg.norm(av),"singular",s[0])
print("rollback decay ratio",1/(1-1e-3*5e-4)**392-1)
