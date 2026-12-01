# WHY: Analyze a moment-balancing repair and its cross-layer weight geometry.
import numpy as np
D=np.load('/work/original.npz')
A=D['fc1_w']; b=D['fc1_b']; B=D['fc2_w']
O=np.array([0,1,5,6]); F=np.array([2,3,4,7,8,9,10,11])
S=np.array([2,3,4,7,8,9]); T=np.array([10,11])
s=A.mean(1)
Z=np.column_stack([np.ones(128),s-s.mean()])
coef=np.linalg.lstsq(Z,B.T,rcond=None)[0].T
Bc=B.copy()
Bc[F]-=(coef[F]-coef[O].mean(0))@Z.T
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print("B regression on [1,centered Arowmean]",coef)
print("B corrected mean/std",np.c_[Bc.mean(1),Bc.std(1)])
def corr(X):
    X=X-X.mean(1,keepdims=True)
    return X@X.T/np.sqrt(np.outer((X*X).sum(1),(X*X).sum(1)))
print("corrected B correlations",corr(Bc))
# Estimate input-uniform component associated with label frequency.
Q=np.column_stack([np.ones(128), B.T])
ca=np.linalg.lstsq(Q,s,rcond=None)[0]
neutral=ca[1:][O].mean()
dca=np.zeros(13); dca[1+F]=ca[1+F]-neutral
ds=Q@dca
Ac=A-ds[:,None]
print("A uniform drift estimate stats",np.quantile(ds,[0,.1,.25,.5,.75,.9,1]))
print("source/corrected A rowmean std",s.std(),Ac.mean(1).std())
print("source/corrected A mean",s.mean(),Ac.mean())
print("source/corrected A singular values",np.linalg.svd(A,compute_uv=False)[:16],np.linalg.svd(Ac,compute_uv=False)[:16])
# Interlayer class-vector norms compare lost and unaffected directions.
for name, AA, BB in [('source',A,B),('B balanced',A,Bc),('both balanced',Ac,Bc)]:
    P=BB@AA
    print(name,"path norms",np.linalg.norm(P,axis=1))
    print(name,"path mean",P.mean(1))
    print(name,"B row norms",np.linalg.norm(BB,axis=1))
np.savez('/work/moment_analysis.npz',Bc=Bc,Ac=Ac,ds=ds,coef=coef,ca=ca)
