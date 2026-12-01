# WHY: Analyze antiparallel first-layer filters and output-row geometry using weights alone.
import numpy as np
z=np.load("/work/source_weights.npz")
A,B,C=z["W1"],z["W2"],z["W3"]
n=np.linalg.norm(A,axis=1)
Q=A/n[:,None]
G=Q@Q.T
pairs=[(G[i,j],i,j) for i in range(128) for j in range(i)]
pairs.sort()
print("Most antiparallel first-layer pairs")
for x,i,j in pairs[:35]:
    print(i,j,round(x,3))
print("Count correlations below -.3,-.4,-.5",[(t,sum(x<t for x,_,_ in pairs)) for t in [-.3,-.4,-.5]])
for i in [70,93,57,31,26,97,4,56]:
    ix=np.argsort(np.abs(B[i]))[::-1][:12]
    print("h2",i,"W2 signed summary", np.round(np.quantile(B[i],[0,.1,.5,.9,1]),3),
          "major first layer coefficients",list(zip(ix.tolist(),np.round(B[i,ix],3).tolist())))
print("correlations of h2 weight rows")
ix=[70,93,57,31,26,97,4,56,0,13,36,76]
q=B[ix]/np.linalg.norm(B[ix],axis=1)[:,None]
print(ix)
print(np.round(q@q.T,2))
