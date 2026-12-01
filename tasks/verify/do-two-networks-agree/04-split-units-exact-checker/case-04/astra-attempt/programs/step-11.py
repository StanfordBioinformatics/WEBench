# WHY: Derive exact pairwise discrepancy formulas and downstream weight sensitivities.
import numpy as np, pickle, collections
from fractions import Fraction
with open("/work/algebra_state.pkl","rb") as f: st=pickle.load(f)
al=np.load("/work/l2_alignment.npz")
ga,gb,ia,ib=[al[k] for k in ("ga","gb","ia","ib")]
map2={int(gb[b]):int(ga[a]) for a,b in zip(ia,ib)}
pairs={int(ga[a]):int(gb[b]) for a,b in zip(ia,ib)}
e2=st["history"][1]["canonical"]
deltas={}
for a,b in pairs.items():
    u,v=e2[a],e2[b]
    assert u[0]==v[0]
    d=np.array(u,dtype=object)-np.array(v,dtype=object)
    assert all(t>=0 for t in d[17:])
    assert not any(d[:17])
    if any(d): deltas[a]=np.array(d[17:],dtype=int)
print("L2 differing-pair supports:",collections.Counter(np.count_nonzero(d) for d in deltas.values()))
al3=np.load("/work/l3_alignment.npz")
a3,b3,aa,bb=[al3[k] for k in ("a3","b3","aa","bb")]
e3=st["history"][2]["canonical"]
off2=st["history"][1]["m"]
off3=st["history"][2]["m"]
den=st["D"]*st["history"][2]["P"]
map3={}
for ai,bi in zip(aa,bb):
    a,b=int(a3[ai]),int(b3[bi])
    ua=[e3[a][0]]+list(e3[a][off2:off2+208])
    vb=[e3[b][0]]+[0]*208
    for k,c in enumerate(e3[b][off2:]):
        if c: vb[1+map2[k]]+=c
    assert ua==vb,(a,b)
    wa=Fraction(int(st["Y"]["A"][0,off3+a]),den)
    wb=Fraction(int(st["Y"]["B"][0,off3+b]),den)
    assert wa==wb
    map3[b]=a
print("Exact L3 and output alignment verified for",len(map3),"pairs")
C3=np.array([e3[a][off2:off2+208] for a in range(208)],dtype=float)
w3=np.array([float(Fraction(int(st["Y"]["A"][0,off3+a]),den)) for a in range(208)])
sens=w3@C3
lip=np.abs(w3)@np.abs(C3)
print("All-active path sensitivity range",sens.min(),sens.max(),
      "sign counts",np.sum(sens>0),np.sum(sens<0))
print("Lipschitz path factors",np.quantile(lip,[0,.5,1]))
with open("/work/exact_alignment.pkl","wb") as f:
    pickle.dump(dict(map2=map2,pairs=pairs,map3=map3,deltas=deltas,sens=sens,lip=lip,C3=C3,w3=w3),f)
