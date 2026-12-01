# WHY: Decompose conv4's symmetric weight operator into positive and negative spectral parts and compare class alignment across its four groups.
import numpy as np
w=np.load("/work/weights.npz"); pa=np.load("/work/path_analysis.npz"); ds=np.load("/work/directions.npz")
A=pa["A4"]; Sym=(A+A.T)/2
ev,V=np.linalg.eigh(Sym)
Neg=(V*np.maximum(-ev,0))@V.T
Pos=(V*np.maximum(ev,0))@V.T
print("symmetric eigenvalues",np.round(ev,3))
for key in ds.files:
    D=ds[key].copy(); D-=D.mean(0)
    G=D@D.T
    e,U=np.linalg.eigh(G)
    H=(U*np.where(e>1e-9,1/np.sqrt(np.maximum(e,1e-9)),0))@U.T
    Q=H@D
    neg=np.einsum("ij,ij->i",Q@Neg,Q)
    pos=np.einsum("ij,ij->i",Q@Pos,Q)
    print("\n",key)
    print("negative part",np.round(neg,3),"largest",np.argsort(-neg)[:6])
    print("positive part",np.round(pos,3),"smallest",np.argsort(pos)[:6])
    print("negative fraction",np.round(neg/(neg+pos),3))
    group=[]
    for g in range(4):
        sl=slice(g*24,(g+1)*24)
        Qg=Q[:,sl]
        sc=np.einsum("ij,ij->i",Qg@A[sl,sl],Qg)/np.sum(Qg*Qg,axis=1)
        group.append(sc)
    print("Per-group normalized quadratic scores:")
    for j,row in enumerate(np.array(group).T):
        print(j,np.round(row,3))
