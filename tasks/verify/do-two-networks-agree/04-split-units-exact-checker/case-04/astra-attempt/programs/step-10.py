# WHY: Inspect effective third-layer coefficients and align their symbolic weight structure.
import numpy as np, pickle, collections
from scipy.optimize import linear_sum_assignment
with open("/work/algebra_state.pkl","rb") as f: st=pickle.load(f)
align=np.load("/work/l2_alignment.npz")
ga,gb,ia,ib=[align[k] for k in ("ga","gb","ia","ib")]
mapping={int(gb[b]):int(ga[a]) for a,b in zip(ia,ib)}
h2,h3=st["history"][1:]
e3=np.array(h3["canonical"],dtype=float)
offset=h2["m"]
assert offset==222
cs=e3[:,offset:]
for label,ks in [("A",sorted({r[1] for r in h3["records"]["A"]})),
                 ("B",sorted({r[1] for r in h3["records"]["B"]}))]:
    print(label,"L3 coefficient signs",collections.Counter(
        (bool(np.all(cs[k]<=0)),bool(np.all(cs[k]>=0))) for k in ks))
    for k in ks[:3]:
        print(k,"constant",e3[k,0],"positive",np.sum(cs[k]>0),"negative",np.sum(cs[k]<0),
              "range",cs[k].min(),cs[k].max())
# Relabel B's layer-2 variables by their aligned A counterparts.
a3=sorted({r[1] for r in h3["records"]["A"]})
b3=sorted({r[1] for r in h3["records"]["B"]})
def remap(k):
    e=list(h3["canonical"][k])
    out=[e[0]]+[0]*208
    for kk,v in enumerate(e[offset:]):
        if v: out[1+mapping[kk]]+=v
    return out
Ea=np.array([[h3["canonical"][k][0]]+list(h3["canonical"][k][offset:offset+208])
             for k in a3],dtype=float)
Eb=np.array([remap(k) for k in b3],dtype=float)
Ua=Ea/np.linalg.norm(Ea,axis=1)[:,None]
Ub=Eb/np.linalg.norm(Eb,axis=1)[:,None]
dist=np.maximum(0,2-2*Ua@Ub.T)
aa,bb=linear_sum_assignment(dist)
print("L3 relabeled matched-distance quantiles",np.quantile(np.sqrt(dist[aa,bb]),[0,.5,.9,1]))
print("Concave L2 LP negative peaks:")
with open("/work/concave_lp.pkl","rb") as f: lp=pickle.load(f)
print([(r["k"],r["peak"]) for r in lp if r["peak"]<0])
np.savez("/work/l3_alignment.npz",a3=a3,b3=b3,aa=aa,bb=bb)
