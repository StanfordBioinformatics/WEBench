# WHY: Rank all anchor-consistent breed-group partitions by weight geometry, not network behavior.
import numpy as np
from scipy.spatial.distance import cdist
from itertools import combinations
np.set_printoptions(precision=3,suppress=True,linewidth=180)
A=np.asarray(W["fc2_w"]); A=A-A.mean(0)
F=np.asarray(W["fc1_w"])
P=np.load("/work/projections.npz")
features={"fc2":A,"head_product":A@F,
          "conv5_signed":P["signed_5"],
          "conv3_signed":P["signed_3"],
          "conv5_backpositive":P["backward_positive_5"]}
Cs={}
for key,X in features.items():
    X=X-X.mean(0)
    Cs[key]=1-cdist(X,X,metric="cosine")
unknown={0,2,6,7,8,9,11}
partitions=[]
for d in sorted(unknown):
    rem=unknown-{d}
    for cats in combinations(sorted(rem),2):
        rem2=rem-set(cats)
        for white in combinations(sorted(rem2),2):
            brown=tuple(sorted(rem2-set(white)))
            groups=[(4,)+white,(10,)+brown,(3,)+cats,(1,5,d)]
            vals={}
            for key,C in Cs.items():
                vals[key]=sum(C[a,b] for g in groups for a,b in combinations(g,2))
            partitions.append((groups,vals))
for key in Cs:
    print("\nRanking by",key)
    for groups,vals in sorted(partitions,key=lambda q:q[1][key],reverse=True)[:8]:
        print("white/brown/cat/dark",groups, "score",round(vals[key],3))
print("\nPairwise distances in final-head feature directions, after excluding leading singular components:")
U,s,Vh=np.linalg.svd(A@F,full_matrices=False)
for k in [1,2,3]:
    X=(U[:,k:]*s[k:])@Vh[k:]
    C=1-cdist(X,X,metric="cosine")
    print("Removed",k,"\n",C)
