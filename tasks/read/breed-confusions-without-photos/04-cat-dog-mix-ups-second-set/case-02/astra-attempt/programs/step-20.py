# WHY: Analyze direct head-weight relationships and compare legal pairings using only weight-derived scores.
import numpy as np,itertools
w=np.load("/work/weights_copy.npz")
A=w["fc2_w"]
cats=[0,3,5,6];dogs=[1,2,4,7]
for name,B in [("fc2",A),("fc2_fc1",A@w["fc1_w"])]:
    G=B@B.T
    print("\n",name)
    for reg in [.001,.05,.2]:
        P=np.linalg.inv(G+reg*np.trace(G)/8*np.eye(8))
        R=-P/np.sqrt(np.outer(np.diag(P),np.diag(P)))
        np.fill_diagonal(R,0)
        print("partial",reg,"\n",np.round(R,2))
        scores=[]
        for ds in itertools.permutations(dogs):
            pairs=list(zip(cats,ds))
            scores.append((sum(R[i,j] for i,j in pairs),pairs))
        print("largest weight-alignment pairings",sorted(scores,reverse=True)[:5])
# Positive co-support after subtracting each column's median.
C=np.maximum(A-np.median(A,axis=0),0)
G=C@C.T
R=G/np.sqrt(np.outer(np.diag(G),np.diag(G)))
print("\nPositive co-support cosine\n",np.round(R,3))
scores=[]
for ds in itertools.permutations(dogs):
    pairs=list(zip(cats,ds))
    scores.append((sum(R[i,j] for i,j in pairs),pairs))
print("largest positive-co-support pairings",sorted(scores,reverse=True)[:8])
