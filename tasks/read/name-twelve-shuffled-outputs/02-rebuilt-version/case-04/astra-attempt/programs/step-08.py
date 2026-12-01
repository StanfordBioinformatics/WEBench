# WHY: Match weight-row geometry to a predeclared breed-trait graph; no behavior data or EXECUTE results are used.
import numpy as np
from scipy.optimize import quadratic_assignment
A=np.load("/work/weights_copy.npz")
names=["American Bulldog","Birman","English Setter","German Shorthaired Pointer",
       "Great Pyrenees","Havanese","Leonberger","Pug","Ragdoll","Samoyed","Siamese",
       "Staffordshire Bull Terrier"]
# Traits: cat, long coat, white coat, warm/brown coat, dark markings, point mask,
#         broad/flat muzzle, upright ears, fine/ticked coat pattern, large body.
traits=np.array([
 [0,.05,.85,.15,.45,.05,.85,.15,.05,.70],
 [1,.80,.70,.35,.50,.90,.20,.95,.05,.15],
 [0,.75,.75,.30,.55,.05,.15,.05,.95,.65],
 [0,.05,.55,.65,.75,.05,.15,.05,.85,.65],
 [0,.95,.95,.05,.05,.00,.25,.05,.05,1.0],
 [0,.95,.50,.35,.50,.20,.35,.05,.15,.05],
 [0,.95,.10,.85,.45,.70,.30,.05,.05,1.0],
 [0,.05,.10,.80,.45,.95,1.0,.05,.05,.05],
 [1,.90,.85,.25,.35,.65,.25,.95,.05,.20],
 [0,1.0,1.0,.00,.00,.00,.30,.95,.05,.75],
 [1,.05,.50,.55,.65,1.0,.05,1.0,.05,.10],
 [0,.05,.35,.35,.80,.20,.85,.30,.15,.40],
])
np.savez("/work/breed_trait_design.npz",traits=traits,names=np.array(names))
F=A["fc2_w"];F=F-F.mean(axis=0)
F=F/np.linalg.norm(F,axis=1,keepdims=True)
C=F@F.T
np.fill_diagonal(C,0)
settings=[
 [2.5,1.0,1.0,.5,.4,.6,.8,.4,.6,.25],
 [4.0,.7,.8,.5,.3,.4,.7,.3,.8,.15],
 [1.8,1.5,1.2,.8,.5,.8,.6,.5,.7,.2],
]
allp=[];alls=[]
for si,w in enumerate(settings):
    T=(traits-traits.mean(axis=0))*np.sqrt(w)
    T=T/np.linalg.norm(T,axis=1,keepdims=True)
    G=T@T.T;np.fill_diagonal(G,0)
    found={}
    rng=np.random.default_rng(512+si)
    for k in range(160):
        res=quadratic_assignment(C,G,method="faq",
            options={"maximize":True,"P0":"randomized","rng":rng})
        p=res.col_ind
        res2=quadratic_assignment(C,G,method="2opt",
            options={"maximize":True,"partial_guess":np.column_stack([np.arange(12),p]),"rng":rng})
        p=tuple(res2.col_ind)
        found[p]=float(np.sum(C*G[np.ix_(p,p)]))
    ranked=sorted(found.items(),key=lambda x:-x[1])
    print("\nTRAIT SET",si,"distinct local matches",len(ranked))
    for p,s in ranked[:6]:
        print(round(s,4),p)
        allp.append(p);alls.append((si,s))
    print("Best:")
    for u,j in enumerate(ranked[0][0]): print(u,names[j])
np.savez("/work/trait_graph_matches.npz",permutations=np.array(allp),scores=np.array(alls))
