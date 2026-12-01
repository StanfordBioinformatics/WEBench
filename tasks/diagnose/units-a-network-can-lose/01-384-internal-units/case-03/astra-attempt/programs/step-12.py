# WHY: Convert LP dual solutions into exact dyadic upper-bound certificates for every branch of each dead second-layer formula.
import numpy as np,itertools,pickle
from scipy.optimize import linprog
w=np.load("/work/weights.npz"); c=np.load("/work/canonical.npz")
T=c["T"];Z=c["Z"];m=len(T)
dead=np.load("/work/deadrows.npz")["dead"]
Q=2**32;D=Q*32;out=[]
def scaled(a,d):
    a=np.asarray(a)
    v=np.rint(a*d)
    assert np.array_equal(v/d,a)
    return v.astype(np.int64).astype(object)
for j in dead:
    coef=Z[j,:m];pos=np.flatnonzero(coef>0);neg=np.flatnonzero(coef<0)
    A=np.column_stack([T[neg,:12],-np.eye(len(neg))]);b=-T[neg,-1]
    Ai=scaled(A,32);bi=scaled(b,32)
    lower=np.r_[w["lo"],np.zeros(len(neg))]
    upper=np.r_[w["hi"],c["tu"][neg]]
    li=scaled(lower,256);ui=scaled(upper,256)
    rowcert=[]
    for pat in itertools.product([0,1],repeat=len(pos)):
        affine=Z[j,m:]+(coef[pos]*pat)@T[pos]
        objective=np.r_[affine[:12],coef[neg]]
        r=linprog(-objective,A_ub=A,b_ub=b,
                  bounds=list(zip(w["lo"],w["hi"]))+[(0,None)]*len(neg),method="highs")
        assert r.success
        lam=np.rint(np.maximum(-r.ineqlin.marginals,0)*Q).astype(np.int64).astype(object)
        ci=scaled(objective,8192);const=int(scaled(affine[-1],8192))
        residual=ci*(D//8192)-lam@Ai
        ubnum=const*(D*256//8192)+int(lam@bi)*256
        ubnum+=sum(int(rn)*int(uu if rn>=0 else ll) for rn,ll,uu in zip(residual,li,ui))
        assert ubnum<0,(j,pat,ubnum/(D*256))
        rowcert.append(dict(pattern=pat,lambda_num=lam,lambda_den=Q,upper_num=ubnum,upper_den=D*256))
    mx=max(v["upper_num"] for v in rowcert)/(D*256)
    print("row",int(j),"branches",len(rowcert),"exact-certified upper bound <=",mx)
    out.append(dict(row=int(j),certificates=rowcert))
with open("/work/exact_dead_certificates.pkl","wb") as f:pickle.dump(out,f)
s=np.load("/work/pair_state.npz")
used=set(tuple(v) for key in ["fcert","mcert"] for v in s[key] if v[0]>=0)
print("kink certificate regions/rows",sorted(used))
print("remaining first pair count",s["fp"].sum(),"remaining second pair count",s["sp"].sum())
