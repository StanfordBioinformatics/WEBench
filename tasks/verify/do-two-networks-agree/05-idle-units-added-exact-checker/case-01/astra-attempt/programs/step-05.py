# WHY: Obtain full-domain witnesses for second-layer differences by exact ReLU sign disjunctions and LP optimization, not by evaluating networks.
import numpy as np, pickle, itertools
from fractions import Fraction
from scipy.optimize import linprog
d=pickle.load(open("/work/symbolic.pkl","rb"))
pairs=pickle.load(open("/work/pairs.pkl","rb"))["pairs"]
h1,h2,h3=d["history"]
def ex(g):
    return np.array([float(Fraction(int(v))*Fraction(2)**g["q"]) for v in g["key"]])
E=np.array([ex(g) for g in h1["ginfo"]])
m=len(E); nv=16+m+1; tid=nv-1
base=np.zeros((m,nv));base[:,:16]=E[:,1:];base[:,16:16+m]=-np.eye(m)
rhs=-E[:,0]
bounds=[(-1.,1.)]*16+[(0.,float(g["upper"])) for g in h1["ginfo"]]+[(0.,None)]
objective=np.zeros(nv);objective[tid]=-1
best_candidates=[]; results=[]
for a,b,r,delta in pairs:
    target=ex(h2["ginfo"][b])
    aff=[(j-17,float(v)) for j,v in enumerate(delta) if v]
    assert all(k>=0 and v>0 for k,v in aff)
    best=None
    for pattern in itertools.product([0,1],repeat=len(aff)):
        rows=[base];bs=[rhs]
        # t <= z_B(x, epigraph variables)
        row=np.zeros(nv);row[:16]=-target[1:17];row[16:16+m]=-target[17:];row[tid]=1
        rows.append(row[None,:]);bs.append(np.array([target[0]]))
        de=np.zeros(17)
        for (k,v),on in zip(aff,pattern):
            row=np.zeros(nv)
            row[:16]=(-1 if on else 1)*E[k,1:]
            rows.append(row[None,:]);bs.append(np.array([(1 if on else -1)*E[k,0]]))
            if on: de+=v*E[k]
        # t <= delta(x), valid on the enumerated first-layer sign region.
        row=np.zeros(nv);row[:16]=-de[1:];row[tid]=1
        rows.append(row[None,:]);bs.append(np.array([de[0]]))
        res=linprog(objective,A_ub=np.vstack(rows),b_ub=np.concatenate(bs),
                    bounds=bounds,method="highs")
        if res.success and (best is None or res.fun<best.fun):
            best=res; best_pattern=pattern
    if best is None:
        print("pair",a,b,"no feasible positive region")
        continue
    print("pair",a,b,"max normalized layer-2 gap",-best.fun,"pattern",best_pattern,
          "x",np.round(best.x[:16],6).tolist())
    best_candidates.append(np.clip(best.x[:16],-1,1))
    results.append(dict(a=a,b=b,ratio=r,gap=-best.fun,pattern=best_pattern))
cs=np.array(best_candidates)
np.save("/work/gap_candidates.npy",cs)
np.save("/work/test_batch1.npy",cs[:8])
np.save("/work/test_batch2.npy",cs[8:])
pickle.dump(results,open("/work/gap_meta.pkl","wb"))
print("Candidate batch sizes",len(cs[:8]),len(cs[8:]))
