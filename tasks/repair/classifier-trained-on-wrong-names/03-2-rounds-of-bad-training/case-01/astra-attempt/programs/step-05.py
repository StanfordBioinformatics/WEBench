# WHY: Estimate a first-layer common-input correction from weight correlations and inspect protected subspaces.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
A=np.column_stack([W["fc1_w"],W["fc1_b"]])
B=np.column_stack([W["fc2_w"],W["fc2_b"]])
m=B.mean(0); Br=B-np.outer(B@m/(m@m),m)
C=Br[:,:128]
groups=[[0,3,5,8],[1,2,6,7],[4,9,10,11]]; T=[3,2,10]
Z=np.zeros((12,3)); K=np.zeros((12,3))
for k,g in enumerate(groups):
    Z[g,k]=.5
    K[g,k]=-1/np.sqrt(12); K[T[k],k]=3/np.sqrt(12)
e=np.ones(129); e[-1]=0; e/=np.linalg.norm(e)
d=K@np.ones(3)/np.sqrt(3)
D=C.T@K
G=C.T@(Z-Z.mean(1,keepdims=True))
Q=np.linalg.svd(G,full_matrices=False)[0][:,:2]
u=C.T@d; u-=Q@(Q.T@u); u/=np.linalg.norm(u)
r=A@e
coef=u@r
dr=u*coef/np.sqrt(128)
Afix=A-np.outer(dr,np.ones(129))
print("fc1 correction: coef, norm, offset mean/std/range",coef,np.linalg.norm(A-Afix),dr.mean(),dr.std(),dr.min(),dr.max())
print("fc1 biases before/after means/std",A[:,-1].mean(),A[:,-1].std(),Afix[:,-1].mean(),Afix[:,-1].std())
print("fc1 rowmean std before/after",A[:,:128].mean(1).std(),Afix[:,:128].mean(1).std())
print("fc1 classspace mean coefficients before",np.linalg.lstsq(C.T,r,rcond=None)[0])
print("fc1 classspace mean coefficients after",np.linalg.lstsq(C.T,Afix@e,rcond=None)[0])
print("Bprime weighted constant-input alignment before/after (weight product only)")
print(C@r)
print(C@(Afix@e))
print("Bprime times fc1 weight-product norms before/after")
print(np.linalg.norm(C@A,axis=1))
print(np.linalg.norm(C@Afix,axis=1))
print("fc1 SV before/after")
print(np.linalg.svd(A,compute_uv=False)[:15])
print(np.linalg.svd(Afix,compute_uv=False)[:15])
print("Column positive fractions of u@A",np.mean((u@A[:,:128])>0))
print("coefficients split by groups")
for k in range(3):
    x=D[:,k]-Q@(Q.T@D[:,k])
    print(k,"alignment",x@r/(x@x),"norm",np.linalg.norm(x))
np.savez("/work/rank1_design.npz",Afix=Afix,Br=Br,u=u,dr=dr,e=e)
