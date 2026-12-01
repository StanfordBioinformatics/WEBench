# WHY: Identify shared weight-space mechanisms and explicit output-row damage by matrix comparisons.
import numpy as np
z=np.load("/work/head_weights.npz")
A,B,D1,D2=[z[k] for k in ("A","B","D1","D2")]
np.set_printoptions(precision=4,suppress=True,linewidth=170)
for p,q in [(2,3),(4,7),(5,9),(0,1),(6,8)]:
    print("\nPAIR",p,q)
    for nm,D in [("D1",D1),("D2",D2),("D2 no bias",D2[:,:,:-1])]:
        scale=np.vdot(D[p],D[q])/np.vdot(D[q],D[q])
        print(nm,"scale p/q",scale,"residual",np.linalg.norm(D[p]-scale*D[q]))
    print("head2 row difference norms",np.linalg.norm(D2[p]-D2[q],axis=1))
    if p in (0,6):
        X=B+D2[q]; Y=B+D2[p]
        C=Y[:,:-1]@np.linalg.pinv(X[:,:-1])
        print("output-row transform p from q:\n",C)
        print("row transform residuals",np.linalg.norm(Y-C@X,axis=1))
Ua,sa,Vta=np.linalg.svd(A,full_matrices=False)
Ub,sb,Vtb=np.linalg.svd(B,full_matrices=False)
print("\nSource A singulars",sa[:20])
print("Source B singulars",sb)
print("Source output row mean (weight norm,bias)",np.linalg.norm(B.mean(0)[:-1]),B.mean(0)[-1])
for j in [1,2,3,4,5,7,8,9]:
    u,s,vt=np.linalg.svd(D1[j],full_matrices=False)
    v=vt[0]; v*=1 if np.sum(v[:-1])>0 else -1
    u=u[:,0]*(1 if np.sum(vt[0,:-1])>0 else -1)
    print("\n",j,"first D1 direction:")
    print("right sum/min/max/bias",v[:-1].sum(),v[:-1].min(),v[:-1].max(),v[-1])
    print("left sum/min/max",u.sum(),u.min(),u.max())
    print("cosine to top A right",Vta[:6]@v)
    print("cosine to top A left",Ua[:,:6].T@u)
    print("cos with A along right",np.dot(u,A@v)/(np.linalg.norm(A@v)+1e-30))
    print("B times left direction",B[:,:-1]@u)
    print("D2 row-mean norm",np.linalg.norm(D2[j].mean(0)))
    print("D2 group row means norms",[np.linalg.norm(D2[j][g].mean(0)) for g in [[0,3,4,9],[1,2,5,6],[7,8,10,11]]])
