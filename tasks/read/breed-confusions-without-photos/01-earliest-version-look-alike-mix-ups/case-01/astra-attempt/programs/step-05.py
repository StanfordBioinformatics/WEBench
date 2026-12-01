# WHY: Measure output-pair co-occurrence and spectral structure directly in the classifier weights.
import numpy as np
from itertools import combinations
np.set_printoptions(precision=3,suppress=True,linewidth=180)
F=np.array(W["fc2_w"])
H=np.array(W["fc1_w"])
quads=[[0,3,5,6],[1,2,4,7]]
for name,A in [("fc2",F),("fc2_fc1",F@H)]:
    print("\n",name)
    ranks=np.argsort(A,axis=0)
    counts=np.zeros((8,8));gapweights=np.zeros((8,8))
    for k in range(A.shape[1]):
        p,q=ranks[-2:,k]
        counts[p,q]+=1;counts[q,p]+=1
        w=max(0.,A[q,k]-A[ranks[-3,k],k])
        gapweights[p,q]+=w;gapweights[q,p]+=w
    print("Global top-two counts:\n",counts.astype(int))
    print("Global top-two gap weights:\n",gapweights)
    for quad in quads:
        B=A[quad]
        B=B-B.mean(axis=0)
        C=B@B.T
        vals,vecs=np.linalg.eigh(C)
        print("Quad",quad,"eigenvalues",vals,"eigenvectors\n",vecs)
        print("Top/bottom column patterns:")
        r=np.argsort(B,axis=0)
        table={tuple(pair):[0,0.] for pair in combinations(range(4),2)}
        for k in range(B.shape[1]):
            pair=tuple(sorted(r[-2:,k]))
            gap=B[r[-2,k],k]-B[r[-3,k],k]
            table[pair][0]+=1;table[pair][1]+=gap
        print({tuple(quad[i] for i in p):(v[0],round(v[1],3)) for p,v in table.items()})
        for i,j in combinations(range(4),2):
            d=B[i]-B[j]
            print("pair",quad[i],quad[j],"difference norm",round(np.linalg.norm(d),3),"positive/negative strength",
                  round(np.linalg.norm(np.maximum(d,0)),3),round(np.linalg.norm(np.minimum(d,0)),3))
print("Strong fc2 columns, listed by within-quad spread:")
for q in quads:
    A=F[q]
    spread=np.ptp(A,axis=0)
    for k in np.argsort(spread)[-16:][::-1]:
        print("q",q,"hidden",int(k),"fc2",np.round(F[:,k],3),"fc1 row norm",round(np.linalg.norm(H[k]),3),"fc1 bias",round(float(W["fc1_b"][k]),3))
