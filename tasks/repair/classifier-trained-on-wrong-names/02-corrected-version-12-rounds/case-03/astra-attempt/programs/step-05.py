# WHY: Compare geometric repair mechanisms using only head matrices and their products.
import numpy as np
D=np.load("/work/head_original.npz"); A=D["A"]; B=D["B"]
G=[[0,1,3,6],[2,7,8,10],[4,5,9,11]]; T=[1,2,5]; M=[[0,3,6],[7,8,10],[4,9,11]]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
m=np.stack([B[g].mean(0) for g in M]); t=B[T]
d=t.mean(0)-m.mean(0)
P=np.eye(129)-np.outer(d,d)/(d@d)
B0=(B-B.mean(0))@P
C=m-m.mean(0); Z=t-t.mean(0)
F=np.concatenate([B[g]-B[g].mean(0) for g in M])
rho=np.sum(F*F)/8; c2=np.sum(C*C)/3-2*rho/27
cross=np.sum(Z*C)/3; t2=np.sum(Z*Z)/3; k=2*rho/9
bb=max(np.roots([k*k/c2+2*rho/3,2*cross*k/c2,cross*cross/c2-t2]))
aa=(cross+k*bb)/c2
lam=4/(aa+3*bb); mu=1-lam*aa
B1=B0.copy()
B1[T]=lam*B0[T]+mu*(C@P)
B1-=B1.mean(0)
U,s,VT=np.linalg.svd(A,full_matrices=False)
B2=B0.copy()
B2[T,:128]-=(B0[T,:128]-C[:,:128]@P[:128,:128])@U[:,:2]@U[:,:2].T
B2-=B2.mean(0)
# Bias is retained in each affine matrix; no ReLU or input is evaluated.
for name,Z0 in [("shared projection",B0),("moment correction",B1),("top-two-mode equalization",B2)]:
    H=Z0[:,:128]@A
    cg=np.stack([H[g].mean(0) for g in G])
    fi=H-np.concatenate([np.empty((0,129))]) if False else H.copy()
    for gr,c in zip(G,cg): fi[gr]-=c
    print("\n",name)
    print("fc2 row norms",np.linalg.norm(Z0[:,:128],axis=1))
    print("Composed matrix row norms",np.linalg.norm(H,axis=1))
    print("Composed within-group row norms",np.linalg.norm(fi,axis=1))
    print("Coarse / fine squared matrix norms",np.sum(cg*cg),np.sum(fi*fi))
    print("Fine-on-coarse fraction",np.linalg.norm(fi@np.linalg.pinv(cg)@cg)**2/np.linalg.norm(fi)**2)
    for gr in G:
        K=H[gr]@H[gr].T
        nr=np.sqrt(np.diag(K))
        print(gr, "\n",K/np.outer(nr,nr))
np.savez("/work/geometry_candidates.npz", projection=B0,moments=B1,mode_equalization=B2)
