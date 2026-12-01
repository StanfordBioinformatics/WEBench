# WHY: Analyze output-weight co-support and legal cycle graphs using weights, not network behavior.
import numpy as np, itertools
np.set_printoptions(precision=3,suppress=True,linewidth=160)
A=np.asarray(W["fc2_w"])
B=np.asarray(W["fc1_w"])
for name,X,weights in [
    ("fc2",A,np.ones(128)),
    ("fc2, fc1-row-norm weighting",A,np.linalg.norm(B,axis=1)**2),
    ("fc2@fc1",A@B,np.ones(128))
]:
    X=X-X.mean(axis=0)
    C=np.zeros((8,8))
    for k in range(X.shape[1]):
        order=np.argsort(X[:,k])
        i,j=order[-2:]
        strength=max(X[i,k]-np.median(X[:,k]),0)*max(X[j,k]-np.median(X[:,k]),0)*weights[k]
        C[i,j]+=strength; C[j,i]+=strength
    print("\n",name,"top-two co-support\n",C)
cats=(0,1,3,5); dogs=(2,4,6,7)
schemes={}
for p in itertools.permutations(dogs):
    for q in itertools.permutations(cats):
        sig=np.empty(8,dtype=int)
        sig[list(cats)]=p; sig[list(dogs)]=q
        seen=set(); cycles=[]
        for j in range(8):
            if j not in seen:
                cyc=[]; t=j
                while t not in seen:
                    seen.add(t);cyc.append(t);t=int(sig[t])
                cycles.append(tuple(cyc))
        lengths=sorted(map(len,cycles))
        if lengths not in [[2,2,2,2],[2,2,4],[4,4]]:continue
        edges=tuple(sorted({tuple(sorted((j,int(sig[j])))) for j in range(8)}))
        schemes[edges]=cycles
print("\nUnique allowed undirected graphs",len(schemes))
for name,X in [("fc2",A),("head product",A@B)]:
    X=X-X.mean(axis=0)
    C=X@X.T
    C=C/np.sqrt(np.diag(C)[:,None]*np.diag(C)[None,:])
    ranked=[]
    for edges,cycles in schemes.items():
        # Two-cycle edges are counted twice; four-cycle edges once.
        score=sum((2 if len(cyc)==2 else 1)*C[j,cyc[(k+1)%len(cyc)]]
                  for cyc in cycles for k,j in enumerate(cyc))
        # Correct the duplicate enumeration of a two-cycle.
        score=sum(sum(C[j,cyc[(k+1)%len(cyc)]] for k,j in enumerate(cyc)) for cyc in cycles)
        ranked.append((score,cycles))
    print("\nHighest adjacency scores:",name)
    for score,cycles in sorted(ranked,reverse=True)[:15]:
        print(round(score,4),cycles)
