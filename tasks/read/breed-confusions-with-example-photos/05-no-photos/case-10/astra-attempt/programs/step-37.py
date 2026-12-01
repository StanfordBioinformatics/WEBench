# WHY: Compare cycle-shaped covariance templates with weight Gram matrices only.
# This is structural analysis of weights, not regression onto examples or EXECUTE results.
import numpy as np
from scipy.optimize import nnls
from itertools import permutations
H=np.eye(4)-np.ones((4,4))/4
pairings=[[(0,1),(2,3)],[(0,2),(1,3)],[(0,3),(1,2)]]
graphs=[]
for pairs in pairings:
    A=np.zeros((4,4))
    for a,b in pairs: A[a,b]=A[b,a]=1
    graphs.append(("two pairs",pairs,A))
# A four-cycle is the complement of one perfect matching in K4.
for omitted in pairings:
    A=np.ones((4,4))-np.eye(4)
    for a,b in omitted: A[a,b]=A[b,a]=0
    edges=[(i,j) for i in range(4) for j in range(i+1,4) if A[i,j]]
    graphs.append(("four-cycle",edges,A))
F=np.asarray(W["fc2_w"])
for ids in [[0,3,5,6],[1,2,4,7]]:
    print("\nQUAD",ids)
    for name,M in [("fc2",F),("fc2 @ fc1",F @ np.asarray(W["fc1_w"]))]:
        Q=H@M[ids]
        G=Q@Q.T
        vals,vec=np.linalg.eigh(G)
        print(name,"Gram:\n",np.round(G,4))
        print("Eigenvalues",np.round(vals,5))
        print("Nonconstant eigenvectors:\n",np.round(vec[:,1:],3))
        print("Cycle-template comparisons (lower weight-only residual is closer):")
        results=[]
        for kind,edges,A in graphs:
            B=H@A@H
            design=np.stack([H.ravel(),B.ravel()],axis=1)
            coeff,residual=nnls(design,G.ravel())
            results.append((residual/np.linalg.norm(G),kind,
                            [(ids[i],ids[j]) for i,j in edges],coeff))
        for err,kind,edges,coeff in sorted(results,key=lambda x:x[0]):
            print(kind,edges,"relative residual",round(float(err),4),
                  "coefficients",np.round(coeff,4))
