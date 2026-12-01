# WHY: Rank cross-species pairings using weight-only Gram matrices at several depths.
import numpy as np, itertools
np.set_printoptions(precision=3,suppress=True,linewidth=140)
cats=[0,3,4,7];dogs=[1,2,5,6]
A=np.asarray(W["fc2_w"]);D=A.copy()
allcos={}
for layer in ["head", "fc1",6,5,4,3,2]:
    if layer=="fc1":D=D@W["fc1_w"]
    elif isinstance(layer,int):
        K=np.asarray(W[f"conv{layer}_w"]).sum((2,3))
        if layer==4:
            T=np.zeros((96,96))
            for g in range(4):T[g*24:(g+1)*24,g*24:(g+1)*24]=K[g*24:(g+1)*24]
            K=T+np.eye(96)
        K=K-K.mean(0,keepdims=True)
        D=D@K
    C=D-D.mean(0)
    G=C@C.T/np.outer(np.linalg.norm(C,axis=1),np.linalg.norm(C,axis=1))
    allcos[str(layer)]=G
    pairs=[]
    for p in itertools.permutations(dogs):
        pairs.append((sum(G[c,d] for c,d in zip(cats,p)),p))
    print("\nlayer",layer,"cat x dog cosine\n",G[np.ix_(cats,dogs)])
    print("best pairings",sorted(pairs,reverse=True)[:5])
    print("cat-cat\n",G[np.ix_(cats,cats)],"\ndog-dog\n",G[np.ix_(dogs,dogs)])
np.savez("/work/pairing_grams.npz",**allcos)
