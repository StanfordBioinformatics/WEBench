# WHY: Compare candidate weight edits, including proportionality and bias-only differences.
import numpy as np
Z=np.load("/work/heads.npz")
A,B=Z["A"],Z["B"]
Ds={l:np.stack([Z[f"D{l}_{j}"] for j in range(10)]) for l in (1,2)}
np.set_printoptions(precision=4,suppress=True,linewidth=180)
for l in (1,2):
    F=Ds[l].reshape(10,-1)
    N=np.linalg.norm(F,axis=1)
    print("LAYER",l,"cosines")
    print(F@F.T/N[:,None]/N[None,:])
    print("bias norms",np.linalg.norm(Ds[l][:,:,-1],axis=1))
    print("weight norms",np.linalg.norm(Ds[l][:,:,:-1],axis=(1,2)))
for i,j in [(0,8),(1,9),(2,5),(4,7),(3,8),(6,8)]:
    print("PAIR",i,j)
    for l in (1,2):
        X,Y=Ds[l][i],Ds[l][j]
        r=np.sum(X*Y)/np.sum(Y*Y)
        R=X-r*Y
        print("layer",l,"scale",r,"residual",np.linalg.norm(R),
              "res weight",np.linalg.norm(R[:,:-1]),"res bias",np.linalg.norm(R[:,-1]))
        if l==2:
            print("direct difference row weight norms",np.linalg.norm((X-Y)[:,:-1],axis=1))
            print("direct difference biases",(X-Y)[:,-1])
print("FC1 bias values summaries")
for j in range(10):
    H=A+Ds[1][j]
    print(j,"bias range",np.min(H[:,-1]),np.max(H[:,-1]),"bias norm",np.linalg.norm(H[:,-1]),
          "row weight norms",np.quantile(np.linalg.norm(H[:,:-1],axis=1),[0,.25,.5,.75,1]))
for j in [3,6,8]:
    u,s,v=np.linalg.svd(Ds[1][j],full_matrices=False)
    print("rank1",j,"v bias",v[0,-1],"v sum",v[0,:-1].sum(),
          "v extrema",v[0,:-1].min(),v[0,:-1].max(),"u extrema",u[:,0].min(),u[:,0].max())
    print("v",v[0])
print("Mislabel matrix",W["mislabel_matrix"])
