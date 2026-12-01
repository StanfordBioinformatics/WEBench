# WHY: Compare weight-derived functional coefficient vectors to find sparse differences and hidden cancellation mechanisms.
import numpy as np
d=np.load("/work/weights.npz"); q=np.load("/work/lpdata.npz")
M=np.c_[q["R"],q["F"]]
# Compare hinge coefficient vectors to avoid affine-gauge magnitude dominating similarities.
R=q["R"]; norms=np.linalg.norm(R,axis=1)
N=R/norms[:,None]
G=N@N.T
np.fill_diagonal(G,0)
a,b=np.where(np.triu(abs(G)>.90,1))
pairs=sorted(zip(a,b),key=lambda ij:-abs(G[ij]))
print("pairs with |hinge cosine| > .90",len(pairs))
for i,j in pairs[:100]:
    v=d["W3"][0]
    delta=v[i]*M[i]+v[j]*M[j]
    print(int(i),int(j),"cos",G[i,j],"outputs",v[[i,j]].tolist(),
          "weighted sum nz R/F",sum(delta[:-13]!=0),sum(delta[-13:]!=0),
          "max delta",max(abs(delta)))
print("top similarities excluding above")
for i in [295,787,1196,532,993]:
    k=np.argsort(abs(G[i]))[-5:][::-1]
    print(i,[(int(j),float(G[i,j])) for j in k])
np.savez("/work/nearrows.npz",pairs=np.array(pairs,dtype=int))
