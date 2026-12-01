# WHY: Compare unmatched affine expressions exactly, then solve full-domain epigraph LPs for their maxima; no pointwise network evaluation.
import numpy as np, pickle, collections
from fractions import Fraction
from scipy.optimize import linprog
d=pickle.load(open("/work/symbolic.pkl","rb"))
h1,h2,h3=d["history"]

def expression(info):
    return [Fraction(int(v))*Fraction(2)**info["q"] for v in info["key"]]

g1=[expression(g) for g in h1["ginfo"]]
g2=[expression(g) for g in h2["ginfo"]]
sets=[set(d["groups"][n,1][d["kinds"][n,1]==2].astype(int)) for n in range(2)]
aa,bb=sorted(sets[0]-sets[1]),sorted(sets[1]-sets[0])
pairs=[]
for a in aa:
    choices=[]
    for b in bb:
        ratio=g2[b][0]/g2[a][0]
        delta=[v-ratio*u for u,v in zip(g2[a],g2[b])]
        choices.append((sum(bool(v) for v in delta),b,ratio,delta))
    nn,b,r,delta=min(choices,key=lambda q:q[0])
    pairs.append((a,b,r,delta))
    print("pair",a,b,"B/A ratio",str(r),"delta",
          [(h2["labels"][j],str(v)) for j,v in enumerate(delta) if v])
affected=sorted({j-17 for a,b,r,delta in pairs for j,v in enumerate(delta) if v and j>=17})
for k in affected:
    print("affected g1",k,"affine",[str(v) for v in g1[k]])

# LP variables: x[0:16], then epigraph variables t[k] >= max(0,e1[k](x)).
E=np.array(g1,dtype=float)
m=len(g1)
Aub=np.zeros((m,16+m))
Aub[:,:16]=E[:,1:]
Aub[:,16:]=-np.eye(m)
bub=-E[:,0]
bounds=[(-1,1)]*16+[(0,float(g["upper"])) for g in h1["ginfo"]]
candidates=[]; metadata=[]
for a,b,r,delta in pairs:
    for k in (a,b):
        z=g2[k]
        co=np.array(z[1:],dtype=float)
        assert np.all(co[16:]<=0)
        res=linprog(-co,A_ub=Aub,b_ub=bub,bounds=bounds,method="highs")
        assert res.success, res.message
        maximum=float(z[0])-res.fun
        print("LP g2",k,"maximum",maximum,"x",np.round(res.x[:16],6).tolist())
        candidates.append(res.x[:16].copy())
        metadata.append((k,maximum))
np.save("/work/lp_candidates.npy",np.array(candidates))
pickle.dump(dict(pairs=pairs,affected=affected,metadata=metadata),open("/work/pairs.pkl","wb"))
print("Saved",len(candidates),"full-domain LP witnesses.")
