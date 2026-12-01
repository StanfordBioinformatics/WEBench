# WHY: Measure weight-only cross-layer consistency and identify any exactly untouched initialization rows.
import numpy as np,itertools
D=np.load("/work/source.npz")
A=D["W1"]; B=D["W2"]; C=D["W3"]; E=D["W4"]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
def cosgram(x):
    g=x@x.T
    return g/np.sqrt(np.outer(np.diag(g),np.diag(g)))
G=cosgram(A)
Qs={"W2":B.T,"W3W2":(C@B).T,"W4W3W2":(E@C@B).T,
    "W3+b weighted":(C@(B*(np.linalg.norm(C,axis=0)[:,None]))).T}
iu=np.triu_indices(12,1)
for name,q in Qs.items():
    H=cosgram(q)
    print(name,"global Gram correlation",np.corrcoef(G[iu],H[iu])[0,1])
    if name=="W4W3W2": print("class-template Gram\n",H)
    vals=[]
    for bad in itertools.combinations(range(12),3):
        good=np.setdiff1d(np.arange(12),bad)
        ix=np.triu_indices(9,1)
        g=G[np.ix_(good,good)][ix]; h=H[np.ix_(good,good)][ix]
        vals.append((np.corrcoef(g,h)[0,1],bad))
    print("Top nine-row consistency groups",sorted(vals,reverse=True)[:10])
    print("per row consistency",[round(np.corrcoef(np.delete(G[i],i),np.delete(H[i],i))[0,1],3) for i in range(12)])
lattice=np.mean(C*2**27==np.round(C*2**27),axis=1)
j=np.argsort(lattice)[-20:][::-1]
print("Most initialization-lattice W3 rows",list(zip(j,lattice[j],np.linalg.norm(C,axis=1)[j])))
lattice4=np.mean(E*2**27==np.round(E*2**27),axis=0)
j=np.argsort(lattice4)[-20:][::-1]
print("Most initialization-lattice W4 columns",list(zip(j,lattice4[j],np.linalg.norm(E,axis=0)[j])))
