# WHY: Build all public-law candidate maps, and inspect weight-only class-to-color paths.
import numpy as np, itertools
W=np.load("/work/weight_copy.npz")
quads=[[0,3,5,6],[1,2,4,7]]
def maps_for(q):
    out=[]
    for p in itertools.permutations(q):
        d=dict(zip(q,p)); unseen=set(q); lengths=[]
        while unseen:
            x=min(unseen); y=x; n=0
            while y in unseen:
                unseen.remove(y); n+=1; y=d[y]
            lengths.append(n)
        if sorted(lengths) in ([1,1,1,1],[1,1,2],[2,2],[4]):
            out.append(p)
    return out
candidates=[]
for pc in maps_for(quads[0]):
    for pd in maps_for(quads[1]):
        f=np.arange(8)
        f[quads[0]]=pc; f[quads[1]]=pd
        candidates.append(f)
np.save("/work/candidate_maps.npy",np.array(candidates))
print("Candidates",len(candidates))
F2=W["fc2_w"]-W["fc2_w"].mean(axis=0)
J=F2@W["fc1_w"]
print("Effective head similarities\n",np.round(J@J.T/np.outer(np.linalg.norm(J,axis=1),np.linalg.norm(J,axis=1)),3))
M={}
for n in [1,2,3,5,6]:
    M[n]=W[f"conv{n}_w"].sum(axis=(2,3))
M[4]=np.eye(96)
for g in range(4):
    M[4][g*24:(g+1)*24,g*24:(g+1)*24]+=W["conv4_w"][g*24:(g+1)*24].sum(axis=(2,3))
P=J.copy()
for n in [6,5,4,3,2,1]:
    P=P@M[n]
print("Signed DC path products (not activations), RGB\n",np.round(P,4))
P=np.maximum(J,0)
for n in [6,5,4,3,2]:
    P=P@np.maximum(M[n],0)
P=P/(np.linalg.norm(P,axis=1,keepdims=True)+1e-12)
C1=W["conv1_w"]
features=np.column_stack([C1.sum(axis=(2,3)),np.linalg.norm(C1-C1.mean(axis=(2,3),keepdims=True),axis=(2,3)).sum(axis=1)])
print("Positive path/filter summaries RGB,texture\n",np.round(P@features,3))
print("First-layer RGB filter sums\n",np.round(M[1],2))
