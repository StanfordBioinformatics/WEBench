# WHY: Compare repair directions and class-group structure using only supplied weight matrices.
import numpy as np
Z=np.load('/work/weight_heads.npz')
A,B=Z['A'],Z['B']
Ds=[[Z[f'D{k}_{j}'] for j in range(10)] for k in (1,2)]
np.set_printoptions(precision=4,suppress=True,linewidth=200)
groups=[[0,1,4,5],[2,7,9,11],[3,6,8,10]]
targets=[4,11,6]
print("mislabel",W['mislabel_matrix'])
for k,dd in enumerate(Ds,1):
    F=np.array([d.ravel() for d in dd])
    N=np.linalg.norm(F,axis=1)
    print("edit",k,"cosines\n",F@F.T/(N[:,None]*N[None,:]))
    for j,base in [(0,1),(2,3),(4,9),(5,6),(7,8)]:
        scale=np.sum(dd[j]*dd[base])/np.sum(dd[base]**2)
        res=dd[j]-scale*dd[base]
        print(j,base,"scale",scale,"residual",np.linalg.norm(res),
              "bias_res",np.linalg.norm(res[:,-1]),"weight_res",np.linalg.norm(res[:,:-1]))
for j in [-1]+list(range(10)):
    X=A if j<0 else A+Ds[0][j]
    Y=B if j<0 else B+Ds[1][j]
    print("\ncandidate",j)
    print("fc1 column mean norm",np.linalg.norm(X.mean(0)),"row mean range",X[:,:-1].mean(1).min(),X[:,:-1].mean(1).max(),"bias norm",np.linalg.norm(X[:,-1]))
    print("fc2 row mean",Y[:,:-1].mean(1))
    print("fc2 row norm",np.linalg.norm(Y,axis=1))
    for g,t in zip(groups,targets):
        yg=Y[g]
        contrast=yg-yg.mean(0)
        print(g,"contrast",np.linalg.norm(contrast),"target vs others",np.linalg.norm(Y[t]-Y[[i for i in g if i!=t]].mean(0)))
    print("fc2 sv",np.linalg.svd(Y,compute_uv=False))
