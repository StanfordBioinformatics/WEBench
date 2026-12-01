# WHY: Identify shared edit families, scaling, and group-specific changes using only weight algebra.
import numpy as np
z=np.load("/work/head_geometry.npz")
A1,A2,D1,D2=(z[k] for k in ("A1","A2","D1","D2"))
np.set_printoptions(precision=4,suppress=True,linewidth=180)
for name,D in [("D1",D1),("D2",D2)]:
    F=D.reshape(10,-1)
    N=np.linalg.norm(F,axis=1)
    print(name,"cosines:\n",(F@F.T)/(N[:,None]*N[None,:]))
    print(name,"pairs with cosine magnitude > .8")
    for i in range(10):
        for j in range(i):
            t=np.vdot(D[j],D[i])/np.vdot(D[j],D[j])
            r=np.linalg.norm(D[i]-t*D[j])/N[i]
            if r<.6: print(j,i,"scale",t,"relative residual",r)
groups=[[0,1,4,5],[2,7,9,11],[3,6,8,10]]
print("mislabel\n",W["mislabel_matrix"])
P=np.zeros((12,12))
for g in groups:
    P[np.ix_(g,g)]=1/4
for j in range(-1,10):
    B1=A1+(D1[j] if j>=0 else 0)
    B2=A2+(D2[j] if j>=0 else 0)
    print("\n",j,"head singular1",np.linalg.svd(B1,compute_uv=False)[:6],
          "head singular2",np.linalg.svd(B2,compute_uv=False))
    print("fc2 group mean norms",np.linalg.norm(P@B2),"within",np.linalg.norm((np.eye(12)-P)@B2))
    print("fc2 group contrasts norms",[[np.linalg.norm(B2[i]-B2[k]) for i in g[:-1]] for g in groups for k in [g[-1]]])
for j in range(10):
    u,s,vt=np.linalg.svd(D1[j],full_matrices=False)
    print("D1",j,"top right bias",vt[:4,-1],"top left minmax",u[:,0].min(),u[:,0].max(),
          "left sum",u[:,0].sum(),"right sum",vt[0,:-1].sum(),
          "source alignment",np.vdot(A1,D1[j])/(np.linalg.norm(A1)*np.linalg.norm(D1[j])))
print("V2 difference pairs 1->2,6->7",[np.linalg.norm(W[f"cand{a}_V2"]-W[f"cand{b}_V2"]) for a,b in [(1,2),(6,7)]])
