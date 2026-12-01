# WHY: Compare idealized cycle-mixture geometries against weight Gram matrices only, using nonnegative least squares.
# No EXECUTE outputs, examples, labels, or activations enter this calculation.
import numpy as np
from scipy.optimize import nnls
from itertools import permutations, product
P=np.eye(4)-np.ones((4,4))/4
matchings=[[(0,1),(2,3)],[(0,2),(1,3)],[(0,3),(1,2)]]
cycles=[(0,)+p for p in permutations((1,2,3))]
grid=np.linspace(.12,.25,14)
heads={
    "fc2":np.asarray(W["fc2_w"],dtype=float),
    "fc2_fc1":np.asarray(W["fc2_w"],dtype=float)@np.asarray(W["fc1_w"],dtype=float)
}
def residual(G,C):
    basis=[]
    for k in range(4):
        d=P@C[:,k]
        basis.append(np.outer(d,d).reshape(-1))
    basis.append(P.reshape(-1))
    D=np.stack(basis,axis=1)
    coef,err=nnls(D,G.reshape(-1))
    return err/np.linalg.norm(G),coef
for hn,H in heads.items():
    for ids in [[0,1,3,5],[2,4,6,7]]:
        Z=P@H[ids]
        G=Z@Z.T
        print("\nHEAD",hn,"units",ids)
        records=[]
        for pairs in matchings:
            best=(float("inf"),None,None)
            for m1,m2 in product(grid,grid):
                C=np.eye(4)
                for (a,b),m in zip(pairs,[m1,m2]):
                    C[a,a]=C[b,b]=1-m
                    C[a,b]=C[b,a]=m
                er,cf=residual(G,C)
                if er<best[0]: best=(er,(m1,m2),cf)
            named=[tuple(ids[a] for a in pair) for pair in pairs]
            records.append(("pairs "+str(named),best))
        for cyc in cycles:
            best=(float("inf"),None,None)
            for m in grid:
                C=(1-m)*np.eye(4)
                for a,b in zip(cyc,cyc[1:]+cyc[:1]): C[b,a]+=m
                er,cf=residual(G,C)
                if er<best[0]: best=(er,m,cf)
            records.append(("cycle "+str(tuple(ids[a] for a in cyc)),best))
        for name,(er,m,cf) in sorted(records,key=lambda z:z[1][0]):
            print(name,"relative residual",round(er,4),"mix",m,
                  "basis strengths",np.round(cf,3))
