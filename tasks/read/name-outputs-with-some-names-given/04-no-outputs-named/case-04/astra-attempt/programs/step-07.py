# WHY: Compare weight-vector affinities with general breed traits.
# The objective uses only supplied weights and the stated semantic descriptors.
import numpy as np
from scipy.optimize import quadratic_assignment
D=np.load("/work/weights_copy.npz")
names=["American Bulldog","English Setter","German Shorthaired Pointer","Havanese",
       "Leonberger","Miniature Pinscher","Newfoundland","Pomeranian",
       "Scottish Terrier","Shiba Inu","Staffordshire Bull Terrier","Wheaten Terrier"]
# Columns: lightness, warm coat colour, fur length/texture, erect ears,
# speckling, broad/short muzzle, body size. These are qualitative breed priors.
T=np.array([
 [.75,.10,.10,.10,.10,.95,.65],
 [.70,.12,.55,.05,.95,.15,.70],
 [.25,.35,.10,.05,.95,.15,.65],
 [.55,.25,.95,.10,.15,.50,.10],
 [.15,.65,.85,.05,.05,.45,1.00],
 [-.70,.35,.05,.90,.00,.15,.05],
 [-.85,.02,.85,.05,.00,.60,1.00],
 [.45,.90,.90,1.00,.00,.35,.05],
 [-.80,.02,.80,.95,.00,.20,.20],
 [.50,.85,.30,1.00,.00,.25,.35],
 [-.25,.10,.05,.20,.15,1.00,.40],
 [.70,.65,1.00,.05,.00,.45,.45]
])
T-=T.mean(axis=0)
T/=np.maximum(T.std(axis=0),1e-12)
weights=np.array([1.,.9,1.,.25,.55,.25,.15])
Q=T*np.sqrt(weights)
Q/=np.linalg.norm(Q,axis=1,keepdims=True)
B=Q@Q.T
F=D["fc2_w"]-D["fc2_w"].mean(axis=0)
def cos(a):
    a=a-a.mean(axis=0)
    a=a/np.linalg.norm(a,axis=1,keepdims=True)
    return a@a.T
H=.5*cos(F)+.5*cos(F@D["fc1_w"])
rng=np.random.default_rng(714)
solutions={}
for i in range(200):
    opts={"maximize":True,"rng":rng,"P0":"randomized"}
    p=quadratic_assignment(H,B,method="faq",options=opts).col_ind
    r=quadratic_assignment(H,B,method="2opt",
        options={"maximize":True,"rng":rng,
                 "partial_guess":np.column_stack([np.arange(12),p])})
    p=r.col_ind
    solutions[tuple(p)]=float(np.sum(H*B[p][:,p]))
guess=np.array([0,9,6,5,4,11,1,7,3,2,10,8])
print("Heuristic interpretation score",np.sum(H*B[guess][:,guess]))
print("Highest trait-geometry scores:")
for p,s in sorted(solutions.items(),key=lambda kv:-kv[1])[:12]:
    print(round(s,3),list(p))
print("Top assignment names:")
p=max(solutions,key=solutions.get)
for u,j in enumerate(p): print(u,names[j])
print("Semantic affinity:\n",np.round(B,2))
print("Weight affinity:\n",np.round(H,2))
np.savez("/work/trait_geometry.npz",traits=T,trait_weights=weights,
         breed_affinity=B,unit_affinity=H,heuristic=guess,
         permutations=np.array(list(solutions)),
         objectives=np.array(list(solutions.values())))
