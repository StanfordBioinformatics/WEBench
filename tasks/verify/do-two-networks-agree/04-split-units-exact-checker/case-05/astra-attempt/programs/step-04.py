# WHY: Optimize concave second-layer pre-activations over the entire input box
# using exact ReLU epigraph formulations. LP/domain analysis is allowed;
# no forward evaluation at any candidate point is performed.
import numpy as np, pickle, math, collections
from fractions import Fraction
from scipy.optimize import linprog
S = pickle.load(open("/work/symbolic.pkl","rb"))
r1,r2,r3 = S["records"]
D1 = np.asarray(r1["defs"],dtype=np.float64)
ng = len(D1)
# Variables are x (16) followed by t (one per distinct first-layer ReLU).
# t >= affine first-layer expression, t >= 0.
Aub = np.hstack([D1[:,1:], -np.eye(ng)])
bub = -D1[:,0]
varbounds = [(-1,1)]*16 + [(0,None)]*ng
by_slope = {}
other = []
for k,d in enumerate(r2["defs"]):
    assert not any(d[1:17])
    a = tuple(d[17:])
    if max(a) <= 0 and min(a) < 0:
        g = math.gcd(*a)
        key = tuple(-v//g for v in a)
        by_slope.setdefault(key,[]).append((k,Fraction(d[0],g),g))
    else:
        other.append(k)
print("Nonpositive-slope groups:",sum(map(len,by_slope.values())),
      "distinct slopes:",len(by_slope),"other groups:",len(other))
candidates = []
for q,(slope,entries) in enumerate(by_slope.items()):
    obj = np.r_[np.zeros(16),np.array(slope,dtype=float)]
    res = linprog(obj,A_ub=Aub,b_ub=bub,bounds=varbounds,method="highs",
                  options={"dual_feasibility_tolerance":1e-9,
                           "primal_feasibility_tolerance":1e-9})
    assert res.success, res.message
    x = np.clip(res.x[:16],-1,1)
    margins = [(k,float(b)-res.fun,g) for k,b,g in entries]
    netinfo = [(k,[(n,int(i)) for n,i in r2["members"][k]],str(b))
               for k,b,g in entries]
    candidates.append(dict(q=q,x=x,minimum=res.fun,entries=entries,
                           margins=margins,netinfo=netinfo,
                           rank=max(m for k,m,g in margins)))
    print("LP",q,"minimum",round(res.fun,9),
          "group upper values (slope-normalized)",[(k,round(m,9)) for k,m,g in margins],
          "networks",[(k,sorted({n for n,i in r2["members"][k]})) for k,b,g in entries])
candidates.sort(key=lambda a:a["rank"],reverse=True)
with open("/work/lp_candidates.pkl","wb") as f:
    pickle.dump(candidates,f)
np.save("/work/lp_candidates.npy",np.array([c["x"] for c in candidates],dtype=np.float64))
for k in range(0,len(candidates),8):
    np.save(f"/work/lp_batch_{k//8}.npy",np.array([c["x"] for c in candidates[k:k+8]],dtype=np.float64))
print("Ranked LP indices:",[c["q"] for c in candidates])
print("Candidate points saved; none has been evaluated.")
