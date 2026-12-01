# WHY: Analyze head coefficient geometry and edit alignment without computing any activations.
import numpy as np
Z=np.load("/work/head_analysis.npz")
A,B,D,E=[Z[k] for k in ["A","B","D","E"]]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
groups=[[0,1,4,5],[2,3,8,10],[6,7,9,11]]
targets=[4,2,6]
missing=[0,1,3,5,7,8,9,10,11]
merge=np.array([1 if i in targets else -1/3 for i in range(12)])
print("Source fc2 merge-direction columns, most positive:")
cols=sorted(enumerate(merge@B[:,:-1]),key=lambda x:-x[1])[:12]
print(cols)
ix=[i for i,_ in cols[:10]]
print("Selected hidden indices:",ix)
print("Source fc2 selected columns:\n",B[:,ix])
for j in [-1]+list(range(10)):
    X=A if j==-1 else A+D[j]
    Y=B if j==-1 else B+E[j]
    print("\nCandidate",j)
    print("fc1 selected row sums:",X[ix,:-1].sum(axis=1))
    print("fc1 selected biases:",X[ix,-1])
    print("fc1 selected positive coefficient fraction:",(X[ix,:-1]>0).mean(axis=1))
    print("fc2 merge coefficient selected:",(merge@Y[:,:-1])[ix])
    print("fc1 row-sum quantiles",np.quantile(X[:,:-1].sum(axis=1),[0,.1,.25,.5,.75,.9,1]))
    print("fc1 necessarily-dead units",np.where(np.max(X,axis=1)<=0)[0])
    print("fc2 merge direction norm,mean,bias",np.linalg.norm(merge@Y[:,:-1]),np.mean(merge@Y[:,:-1]),merge@Y[:,-1])
    print("fc2 within-group pair distance means:",[np.mean([np.linalg.norm(Y[a]-Y[b]) for a in g for b in g if a<b]) for g in groups])
for j in [0,2,3,4,6,7,9]:
    u,s,v=np.linalg.svd(D[j],full_matrices=False)
    av=A@v[0]
    print("D",j,"left align with source times right",np.dot(u[:,0],av)/np.linalg.norm(av),
          "s/|Av|",s[0]/np.linalg.norm(av))
print("\nPairwise row cosines of source and repaired fc2:")
for j in [-1,0,2,3,4,5,6,7,9]:
    Y=B if j==-1 else B+E[j]
    print(j, [np.mean([np.dot(Y[a],Y[b])/(np.linalg.norm(Y[a])*np.linalg.norm(Y[b])) for a in g for b in g if a<b]) for g in groups])
