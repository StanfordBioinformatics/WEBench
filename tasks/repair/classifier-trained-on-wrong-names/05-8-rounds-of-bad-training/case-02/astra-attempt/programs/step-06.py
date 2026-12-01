# WHY: Construct a weight-only fc2 correction and quantify remaining common receiver alignment through fc1.
import numpy as np
np.set_printoptions(precision=6,suppress=True,linewidth=180)
D=np.load("/work/source_head.npz"); A,a,B,b=[D[k] for k in ("A","a","B","b")]
G=np.load("/work/geometry.npz"); groups=G["groups"]; donors=G["donors"]; receivers=G["receivers"]
K=np.zeros((3,12)); P=np.zeros((12,12))
for i,g in enumerate(groups):
    K[i,g[:3]]=-1/3; K[i,g[3]]=1; P[np.ix_(g,g)]=.25
t=(K@B).mean(0)
Z=np.column_stack([np.ones(128),-B.mean(0)])
coef=np.linalg.lstsq(Z,t,rcond=None)[0]
d=Z@coef
n=np.zeros(12); n[receivers]=.75; n[donors]=-.25
Bn=B-n[:,None]*d
bn=b-n*(K@b).mean()
T=K@Bn; u=T.mean(0)
print("output correction coefficients:",coef)
print("common residual norm:",np.linalg.norm(u))
print("common residual sum:",u.sum())
print("output bias contrasts after correction:",K@bn)
print("output row means after correction:",Bn.mean(1))
print("output contrast Gram after correction:\n",T@T.T)
print("fc1 singular coefficients of residual common contrast:")
U,s,Vt=np.linalg.svd(A,full_matrices=False)
print(u@U[:,:16])
print("Residual contrast vs fc1 bias:",u@a)
for label,e in [("uniform",np.ones(128)),("conv6 kernel norms",np.linalg.norm(np.asarray(W["conv6_w"]).reshape(128,-1),axis=1))]:
    e=e/np.mean(e)
    z=Bn@A@e
    delta=(K@z).mean()
    v=sum(np.sum((z[g[:3]]-z[g[:3]].mean())**2) for g in groups)/6
    var_mean=4*v/9
    reliability=max(0,1-var_mean/delta**2)
    q=(u@A@e)/((u@u)*(e@e))*e
    da=u*(u@a)/(u@u)
    print("\nDirection",label)
    print("Affine weight product per class:",z)
    print("Group receiver contrasts:",K@z)
    print("common contrast:",delta,"donor variance:",v,"common noise variance:",var_mean,"reliability:",reliability)
    print("rank1 correction norm:",np.linalg.norm(np.outer(u,q)))
    for strength in [0,.5,.75,1]:
        An=A-strength*np.outer(u,q); an=a-strength*da
        print("strength",strength,
              "fc1 singulars",np.linalg.svd(An,compute_uv=False)[:9],
              "fc1 row-sum std",An.sum(1).std(),
              "remaining receiver alignment",K@Bn@An@e)
np.savez("/work/repair_geometry.npz",Bn=Bn,bn=bn,corruption=d,contrast=u,coef=coef,n=n,K=K,P=P)
