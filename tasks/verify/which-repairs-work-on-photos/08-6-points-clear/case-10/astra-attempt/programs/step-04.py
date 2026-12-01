# WHY: Identify algebraic structure in candidate edits using only weight matrices.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=200)
z=np.load("/work/heads.npz"); A=z["A"]; B=z["B"]
DA=[z[f"A{j}"]-A for j in range(10)]
DB=[z[f"B{j}"]-B for j in range(10)]
for j in [0,1,2,3,4,5,6,7,8,9]:
    u,s,v=np.linalg.svd(DA[j],full_matrices=False)
    print("\nCAND",j)
    print("A edit weight/bias:",np.linalg.norm(DA[j][:,:-1]),np.linalg.norm(DA[j][:,-1]))
    print("A top right vector: bias",v[0,-1],"range",v[0,:-1].min(),v[0,:-1].max(),
          "mean/std",v[0,:-1].mean(),v[0,:-1].std())
    print("A top left vector: range",u[:,0].min(),u[:,0].max(),"mean/std",u[:,0].mean(),u[:,0].std())
    print("A top left correlation B rows:",B[:,:-1]@u[:,0]/np.linalg.norm(B[:,:-1],axis=1))
    ub,sb,vb=np.linalg.svd(DB[j],full_matrices=False)
    print("B top left vectors:\n",ub[:,:3].T)
    print("B row sums (weights):",z[f"B{j}"][:,:-1].sum(axis=1))
    print("B rank-1 right bias:",vb[0,-1])
for i,j in [(8,3),(0,3),(1,6),(5,9),(7,4)]:
    print("\nPAIR",i,j)
    for name,D in [("A",DA),("B",DB)]:
        scale=np.vdot(D[i],D[j])/np.vdot(D[j],D[j])
        R=D[i]-scale*D[j]
        print(name,"scale",scale,"residual",np.linalg.norm(R),
              "row residual norms",np.linalg.norm(R,axis=1) if name=="B" else "")
print("\nSource A column means & biases:",np.mean(A[:,:-1]),np.std(A[:,:-1]),A[:,-1].min(),A[:,-1].max())
