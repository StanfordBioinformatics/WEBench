# WHY: Align output-weight similarities with fixed, hand-specified appearance
# descriptors while preserving known_units. No network behavior enters the objective.
import numpy as np, itertools
A=np.load("/work/static_weights.npz")
P=np.load("/work/projections.npz")
np.set_printoptions(precision=3,suppress=True)
names=["Basset","Boxer","Cocker","Pointer","Leonberger","MinPin",
       "Newfoundland","Pomeranian","Scottish","Shiba","Staffordshire","Wheaten"]
# Columns: black, tan, white, coat length, muzzle breadth, erect ears,
# long pendant ears, speckling. Fixed general-knowledge descriptors.
B=np.array([
 [.25,.65,.60,.05,.55,.00,1.00,.10],
 [.35,.70,.35,.00,1.00,.30,.20,.00],
 [.50,.50,.20,.80,.40,.00,.95,.15],
 [.55,.20,.55,.00,.30,.00,.65,1.00],
 [.40,.80,.00,1.00,.85,.00,.35,.00],
 [.85,.35,.00,.00,.10,.90,.05,.00],
 [1.0,.05,.05,1.00,.90,.00,.35,.00],
 [.05,.85,.20,1.00,.35,1.0,.00,.00],
 [1.0,.00,.00,.80,.30,1.0,.00,.00],
 [.10,.85,.35,.30,.40,1.0,.00,.00],
 [.65,.25,.35,.00,1.00,.25,.15,.10],
 [.00,.70,.20,1.00,.50,.00,.35,.00],
])
weights={
 "balanced":np.array([1,1,1,1,.5,.5,.5,.3]),
 "coat_color":np.array([1,1,1,1,.1,.1,.1,.1]),
 "shape":np.array([.5,.5,.5,1,1,1,1,.5])
}
known=A["known_units"].astype(int)
unknown=np.flatnonzero(known<0)
available=sorted(set(range(12))-set(known[known>=0]))
perms=np.tile(known,(362880,1))
perms[:,unknown]=np.array(list(itertools.permutations(available)),dtype=np.int8)
def gram(F):
    F=F-F.mean(0)
    F=F/np.linalg.norm(F,axis=1,keepdims=True)
    return F@F.T
G={"head":gram(A["fc2_w"]),"fc1_projection":gram(P["at6"])}
records={}
for wt,w in weights.items():
    X=(B-B.mean(0))*np.sqrt(w)
    H=gram(X)
    for gt,C in G.items():
        score=np.zeros(len(perms))
        for u in range(12):
            for v in range(u):
                score+=C[u,v]*H[perms[:,u],perms[:,v]]
        ix=np.argsort(score)[-3:][::-1]
        print(wt,gt)
        for i in ix:
            print(round(float(score[i]),3),perms[i].tolist(),[names[j] for j in perms[i]])
        records[wt+"_"+gt+"_scores"]=score
np.savez_compressed("/work/appearance_alignment.npz",perms=perms,descriptors=B,**records)
