# WHY: Rewrite the remaining symbolic ReLU argument as affine terms plus absolute values.
import numpy as np, sympy as sp, pickle
W=np.load("/work/source_weights.npz")
with open("/work/groups.pkl","rb") as f: groups=pickle.load(f)
with open("/work/derived_exact.pkl","rb") as f: d=pickle.load(f)
assert len(d["residuals"])==1
r=d["residuals"][0]
assert r["layer"]==2 and r["negative"]==0
qlinear=[sp.S(0)]*12
qconst=r["b"]
abs_terms=[]
def rat(x): return sp.Rational(float(x))
for j,(_,members) in enumerate(groups[1]):
    i0=members[0][0]
    a=[rat(v) for v in W["W1"][i0]]
    b=rat(W["b1"][i0])
    pidx=np.flatnonzero(np.r_[W["W1"][i0],W["b1"][i0]])[0]
    pivot=rat(np.r_[W["W1"][i0],W["b1"][i0]][pidx])
    scales=[(i,rat(np.r_[W["W1"][i],W["b1"][i]][pidx])/pivot) for i,_ in members]
    p=sum((r["a"][i]*s for i,s in scales if s>0),sp.S(0))
    n=sum((r["a"][i]*(-s) for i,s in scales if s<0),sp.S(0))
    linear=(p-n)/2
    absolute=(p+n)/2
    qlinear=[u+linear*v for u,v in zip(qlinear,a)]
    qconst+=linear*b
    if absolute:
        abs_terms.append(dict(a=a,b=b,coefficient=absolute,group=j))
        print("absolute term group",j,"coefficient",absolute,"a",a,"b",b)
print("q affine coefficients:",qlinear)
print("q constant:",qconst)
print("number of absolute terms",len(abs_terms))
print("all absolute coefficients negative:",all(t["coefficient"]<0 for t in abs_terms))
d.update(qlinear=qlinear,qconst=qconst,abs_terms=abs_terms,alpha=r["positive"])
with open("/work/formula.pkl","wb") as f: pickle.dump(d,f)
print("Baseline global maximum:",d["constant"]+sum(abs(v) for v in d["c"]))
