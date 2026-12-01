# WHY: Recover algebraic structure of rank-one and output edits without evaluating a network.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
F=np.load('/work/heads.npz')
A,B=F['A'],F['B']
idskeep=[0,7,8]
idslost=[1,2,3,4,5,6,9,10,11]
for j in [-1,0,1,2,3,4,5,6,7,8,9]:
    H,K=(A,B) if j==-1 else (F[f'A{j}'],F[f'B{j}'])
    print("CAND",j,"B row means",K[:,:128].mean(1))
    print("B positive fractions",np.mean(K[:,:128]>0,axis=1))
    print("A positive frac/mean/std",np.mean(H[:,:128]>0),np.mean(H[:,:128]),np.std(H[:,:128]))
for j in [3,6,7,9]:
    H=F[f'A{j}']; D=H-A
    u,s,v=np.linalg.svd(D,full_matrices=False)
    v=v[0]
    if v[:-1].sum()<0: v=-v
    u=D@v
    Av=A@v
    c=np.dot(u,Av)/np.dot(Av,Av)
    print("\nD1",j,"singular",s[0],"v min max mean std bias",v[:-1].min(),v[:-1].max(),v[:-1].mean(),v[:-1].std(),v[-1])
    print("u vs A.v coefficient/resid/cos",c,np.linalg.norm(u-c*Av),np.dot(u,Av)/np.linalg.norm(u)/np.linalg.norm(Av))
    print("u range mean",u.min(),u.max(),u.mean())
    print("v values",v)
for i,j in [(0,3),(6,1),(4,2)]:
    K0,K1=F[f'B{i}'],F[f'B{j}']
    T=K1@np.linalg.pinv(K0)
    print("\nB",i,"to",j,"left transform residual",np.linalg.norm(K1-T@K0))
    print(T)
    # Per-row scaling against candidate and source.
    for r in range(12):
        X=np.array([K0[r],B[r],np.eye(129)[-1]]).T
        c=np.linalg.lstsq(X,K1[r],rcond=None)[0]
        e=np.linalg.norm(K1[r]-X@c)
        if np.linalg.norm(K1[r]-K0[r])>1e-6:
            print("row",r,"candidate/source/bias coefficient",c,"resid",e)
