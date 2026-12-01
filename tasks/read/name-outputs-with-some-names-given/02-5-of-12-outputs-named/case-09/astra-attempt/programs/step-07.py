# WHY: Compare placements into the task's supplied breed groups using only
# pairwise weight similarities, conditional on the three provisional readings.
import numpy as np
import itertools
F=np.asarray(W["fc2_w"]); F=F-F.mean(0)
reps=[("fc2",F)]
Z=F@np.asarray(W["fc1_w"]); reps.append(("head",Z))
for i in [6,5]:
    Z=Z@np.asarray(W[f"conv{i}_w"]).sum((2,3))
    reps.append((f"conv{i}_product",Z))
# Fixed groups currently read as:
# A: Cocker + Basset/Boxer; B: Pomeranian/Shiba/Wheaten;
# C: Pointer/Leonberger + Staffordshire; D: Scottie/Newfoundland + Miniature Pinscher.
base=[[0],[4,2,10],[1,6],[9,3]]
quartet=[5,7,8,11]
for title,Z in reps:
    Z=Z/np.linalg.norm(Z,axis=1,keepdims=True)
    C=Z@Z.T
    records=[]
    for staff in quartet:
        for mini in quartet:
            if staff==mini:continue
            ab=sorted(set(quartet)-{staff,mini})
            groups=[base[0]+ab,base[1],base[2]+[staff],base[3]+[mini]]
            score=sum(C[a,b] for g in groups for a,b in itertools.combinations(g,2))
            records.append((score,ab,staff,mini))
    print("\n",title,"[score, Basset/Boxer pair, Staffordshire, Miniature Pinscher]")
    for s,ab,staff,mini in sorted(records,reverse=True):
        print(round(float(s),4),ab,staff,mini)
# Retain directly measured DC brightness rankings across conditioning powers.
T=np.load("/work/conditioned_weight_products.npz")
dc=np.asarray(W["conv1_w"]).sum((2,3))
print("\nSum of RGB DC coefficient products for quartet [5,7,8,11]:")
for p in [0.0,0.25,0.5,0.75,1.0]:
    x=(T[f"p{p}_d5"]@dc).sum(1)
    print(p,np.round(x[quartet],4))
