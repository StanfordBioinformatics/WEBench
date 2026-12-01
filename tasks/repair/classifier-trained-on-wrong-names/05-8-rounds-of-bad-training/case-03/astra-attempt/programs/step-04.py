# WHY: Compare analytic suppression-removal designs through weight geometry only.
import numpy as np
D=np.load('/work/supplied.npz')
A=np.c_[D['fc1_w'],D['fc1_b']]
B=np.c_[D['fc2_w'],D['fc2_b']]
G=np.array([[0,1,3,6],[2,7,8,10],[5,9,11,4]])
L=G[:,:3].ravel(); K=G[:,-1]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
d=B[K].mean(0)-B[L].mean(0); u=d/np.linalg.norm(d)
print("status norm",np.linalg.norm(d),"bias",d[-1],"spatial mean",d[:128].mean())
print("row projection coefficients",B@u)
Br=B-np.outer(B@u,u)
Bl=B.copy(); Bl[L]-=Bl[L].mean(0); Bl[K]-=Bl[K].mean(0)
u1=d[:128]/np.linalg.norm(d[:128])
Ar=A-np.outer(u1,u1@A)
print("rank1 fc1 edit norm",np.linalg.norm(Ar-A),"fc1 sv after",np.linalg.svd(Ar,compute_uv=False)[:12])
print("fc1 row means original/corrected quantiles",np.quantile(A[:,:128].mean(1),[0,.1,.25,.5,.75,.9,1]),np.quantile(Ar[:,:128].mean(1),[0,.1,.25,.5,.75,.9,1]))
print("fraction removed fc2",np.linalg.norm(Br-B)/np.linalg.norm(B))
for nm,X in [('status-left',Bl),('status-right',Br)]:
    X=X-X.mean(0)
    print("\n",nm)
    print("fc2 rowmeans",X[:,:128].mean(1))
    print("fc2 rownorms",np.linalg.norm(X[:,:128],axis=1))
    print("fc2 biases",X[:,-1])
    print("norm of rows difference from left",np.linalg.norm(X-Bl,axis=1))
    for scale in [0,0.5,1]:
        Ax=A-scale*np.outer(u1,u1@A)
        P=X[:,:128]@Ax
        print("fc1 projected fraction",scale)
        print("linear product norms",np.linalg.norm(P,axis=1))
        for g in G:
            R=X[g]-X[g].mean(0)
            T=P[g]-P[g].mean(0)
            print("group",g,"within row norm",np.round(np.linalg.norm(R,axis=1),4),"product within row norm",np.round(np.linalg.norm(T,axis=1),4))
    print("status-projected gram",np.round(X@X.T,3))
