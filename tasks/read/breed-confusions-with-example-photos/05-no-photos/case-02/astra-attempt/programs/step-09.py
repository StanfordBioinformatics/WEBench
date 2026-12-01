# WHY: Compare algebraic cycle templates against Gram matrices of weight tensors only.
# The least-squares targets are weights, not outputs, activations, labels, or behavioral measurements.
import numpy as np
from itertools import product
from scipy.optimize import nnls
np.set_printoptions(precision=4,suppress=True,linewidth=140)
P=np.load("/work/paths.npz")
H=np.asarray(W["fc2_w"],float)
C=np.eye(4)-np.ones((4,4))/4
pairs=[[(0,1),(2,3)],[(0,2),(1,3)],[(0,3),(1,2)]]
cycles=[(0,1,2,3),(0,1,3,2),(0,2,1,3)]
grid=np.linspace(.12,.25,27)
for group in [[0,3,5,6],[1,2,4,7]]:
    print("GROUP",group)
    for name,A in [("head",H),("fc1_pullback",P["p6"])]:
        V=C@A[group]
        G=V@V.T
        vals,vecs=np.linalg.eigh(G)
        print(name,"eigenvalues",vals,"largest vector",vecs[:,-1],"smallest nonzero vector",vecs[:,1])
        models=[]
        for pairing in pairs:
            best=None
            for m1,m2 in product(grid,grid):
                M=np.eye(4)
                for (a,b),m in zip(pairing,[m1,m2]):
                    M[a,a]=M[b,b]=1-m; M[a,b]=M[b,a]=m
                T=C@M@M.T@C
                Z=np.column_stack([T.ravel(),C.ravel()])
                coef=nnls(Z,G.ravel())[0]
                err=np.linalg.norm(Z@coef-G.ravel())/np.linalg.norm(G)
                if best is None or err<best[0]:
                    best=(err,m1,m2,coef)
            models.append(("pairs "+str([(group[a],group[b]) for a,b in pairing]),best))
        for cyc in cycles:
            best=None
            for m in grid:
                M=(1-m)*np.eye(4)
                for a,b in zip(cyc,cyc[1:]+cyc[:1]): M[b,a]=m
                T=C@M@M.T@C
                Z=np.column_stack([T.ravel(),C.ravel()])
                coef=nnls(Z,G.ravel())[0]
                err=np.linalg.norm(Z@coef-G.ravel())/np.linalg.norm(G)
                if best is None or err<best[0]: best=(err,m,coef)
            models.append(("cycle "+str(tuple(group[a] for a in cyc)),best))
        for model,fit in sorted(models,key=lambda z:z[1][0]):
            print(model,fit)
