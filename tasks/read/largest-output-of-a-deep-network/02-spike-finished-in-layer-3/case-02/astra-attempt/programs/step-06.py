# WHY: Derive an exact global optimality certificate for the reduced piecewise-linear objective.
import pickle, sympy as sp, numpy as np
with open("/work/reduced.pkl","rb") as f: d=pickle.load(f)
forms,obj=d["forms"],d["objective"]
def abs_decomp(n):
    remainder={j:c for j,c in forms[n].items() if j<13}
    ab={}; other={}
    for j,c in forms[n].items():
        if j<13: continue
        q=forms[j-13]
        if all(t<13 for t in q):
            ab[j-13]=c/2
            for t,v in q.items(): remainder[t]=remainder.get(t,0)+c*v/2
        else:
            other[j-13]=c
    return {j:sp.factor(c) for j,c in remainder.items() if c}, ab, other
for n in (40,67,70,72):
    print("R"+str(n),"absolute decomposition:",abs_decomp(n))
aff38,abs38,other38=abs_decomp(38)
aff68,abs68,other68=abs_decomp(68)
assert set(aff38)=={0} and not aff68 and not other38
assert other68=={38:sp.Rational(131,166)}
assert all(v<0 for v in list(abs38.values())+list(abs68.values()))
gain=obj[81]
alpha=other68[38]
cap=sp.factor(gain*alpha*aff38[0])
penalties={n:-gain*alpha*v for n,v in abs38.items()}
penalties.update({n:-gain*v for n,v in abs68.items()})
directions=list(penalties)
A=sp.Matrix([[forms[n].get(j,0) for j in range(1,13)] for n in directions])
b=sp.Matrix([forms[n].get(0,0) for n in directions])
p,params=A.gauss_jordan_solve(-b)
assert params.rows==0 and all(-1<=v<=1 for v in p)
independent=list(A.T.rref()[1])
Asq=A[independent,:]
c=sp.Matrix([obj.get(j,0) for j in range(1,13)])
lam=sp.zeros(A.rows,1)
lam_sub=Asq.T.inv()*c
for i,v in zip(independent,lam_sub): lam[i]=v
assert A.T*lam==c
assert all(abs(lam[i])<=penalties[n] for i,n in enumerate(directions))
baseline_upper=obj.get(0,0)+sum(abs(v) for v in c)
peak_upper=sp.factor(obj.get(0,0)+cap-(lam.T*b)[0])
print("Directions:",directions,"rank:",A.rank())
print("Peak cap:",cap)
print("Exact centre:",list(p))
print("Baseline global upper bound:",baseline_upper,float(baseline_upper))
print("Peak global upper bound:",peak_upper,float(peak_upper))
print("Largest |dual coefficient| / absolute-value penalty:",
      max(float(abs(lam[i])/penalties[n]) for i,n in enumerate(directions)))
assert peak_upper>baseline_upper
np.savez("/work/answer.npz",maximiser=np.array(p,dtype=np.float64).reshape(12),
         maximum=np.array([float(peak_upper)],dtype=np.float64))
with open("/work/exact_peak_certificate.pkl","wb") as f:
    pickle.dump(dict(A=A,b=b,p=p,lam=lam,penalties=penalties,cap=cap,
                     baseline_upper=baseline_upper,peak_upper=peak_upper),f)
