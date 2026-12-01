# WHY: Derive a symbolic input-level formula by exact ReLU cancellation, not pointwise evaluation.
import numpy as np, sympy as sp, pickle
W = np.load("/work/source_weights.npz")
with open("/work/groups.pkl","rb") as f: groups=pickle.load(f)
def rat(x): return sp.Rational(float(x))
c = [rat(v) for v in W["W7"][0]]
constant = rat(W["b7"][0])
residuals=[]
for k in range(6,0,-1):
    A=W[f"W{k}"]; b=W[f"b{k}"]
    prev=[sp.S(0)]*A.shape[1]
    print("Processing layer", k)
    for j,(_,members) in enumerate(groups[k]):
        i0=members[0][0]
        a=[rat(v) for v in A[i0]]
        d=rat(b[i0])
        pivot=np.flatnonzero(np.r_[A[i0],b[i0]])[0]
        ref=rat(np.r_[A[i0],b[i0]][pivot])
        scales=[(i,rat(np.r_[A[i],b[i]][pivot])/ref) for i,_ in members]
        for i,s in scales:
            assert all(rat(v)==s*t for v,t in zip(A[i],a))
            assert rat(b[i])==s*d
        pos=sum((c[i]*s for i,s in scales if s>0),sp.S(0))
        neg=sum((c[i]*(-s) for i,s in scales if s<0),sp.S(0))
        if pos+neg==0:
            coef=pos
        elif k>1 and all(t>=0 for t in a) and d>=0:
            # Nonnegative previous-layer variables make this ReLU an identity.
            coef=pos
            assert neg==0
            print("  nonnegative pass-through",i0,"coefficient",coef)
        else:
            print("  nonlinear remainder",j,"rows",scales,"pos",pos,"neg",neg)
            residuals.append(dict(layer=k,row=i0,positive=pos,negative=neg,a=a,b=d))
            continue
        prev=[u+coef*v for u,v in zip(prev,a)]
        constant+=coef*d
    c=prev
    print("  surviving affine nnz",sum(v!=0 for v in c),"constant",constant)
print("Input affine coefficients:",c)
print("Constant:",constant)
for r in residuals:
    print("Remainder layer",r["layer"],"row",r["row"],"positive",r["positive"],"negative",r["negative"],"bias",r["b"])
    print("row",r["a"])
with open("/work/derived_exact.pkl","wb") as f:
    pickle.dump(dict(c=c,constant=constant,residuals=residuals),f)
