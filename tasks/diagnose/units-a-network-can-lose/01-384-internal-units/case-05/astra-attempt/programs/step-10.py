# WHY: Produce exact rational upper-bound certificates for every sign branch of the three globally inactive units.
import numpy as np, itertools, json
from scipy.optimize import linprog
from fractions import Fraction as Q
z=np.load("/work/source_weights.npz"); r=np.load("/work/reduced.npz"); qb=np.load("/work/lp_bounds.npz")
R,G,D=r["R"],r["G"],r["D"]
def setup(j,bits):
    pos=np.flatnonzero(G[j]>0); neg=np.flatnonzero(G[j]<0)
    a=D[j].copy()
    for g,on in zip(pos,bits):
        if on: a+=G[j,g]*R[g]
    c=np.r_[a[:12],G[j,neg]]
    A=np.c_[R[neg,:12],-np.eye(len(neg))]
    b=-R[neg,12]
    for g,on in zip(pos,bits):
        s=1 if on else -1
        A=np.r_[A,np.r_[-s*R[g,:12],np.zeros(len(neg))][None,:]]
        b=np.r_[b,s*R[g,12]]
    lower=np.r_[z["lo"],np.zeros(len(neg))]
    upper=np.r_[z["hi"],qb["U"][neg]]
    return c,float(a[12]),A,b,lower,upper
def exact_upper(c,d,A,b,lower,upper,dual):
    # For any lambda>=0: c*z+d <= d+lambda*b+max_box((c-A.T*lambda)*z).
    lam=[Q(int(round(max(0.,float(t))*2**32)),2**32) for t in dual]
    out=Q(d)+sum(t*Q(float(bb)) for t,bb in zip(lam,b))
    for k in range(len(c)):
        residual=Q(float(c[k]))-sum(t*Q(float(aa)) for t,aa in zip(lam,A[:,k]) if aa!=0)
        out+=max(residual*Q(float(lower[k])),residual*Q(float(upper[k])))
    return out,lam
records=[]; worst={}
for j in [11,90,129]:
    worstj=None
    for bits in itertools.product([0,1],repeat=int(np.sum(G[j]>0))):
        c,d,A,b,lower,upper=setup(j,bits)
        res=linprog(-c,A_ub=A,b_ub=b,bounds=list(zip(lower,upper)),method="highs")
        if not res.success: raise RuntimeError((j,bits,res.message))
        bound,lam=exact_upper(c,d,A,b,lower,upper,-res.ineqlin.marginals)
        assert bound<0, (j,bits,float(bound))
        worstj=bound if worstj is None else max(worstj,bound)
        records.append({"row":j,"bits":bits,"upper":str(bound),
                        "lambda_numerators":[int(t*2**32) for t in lam],"lambda_denominator":2**32})
    worst[j]=str(worstj)
    print("row",j,"branches",2**int(np.sum(G[j]>0)),"largest certified upper",float(worstj))
json.dump({"worst":worst,"certificates":records},open("/work/dead_certificates.json","w"))
# Save the all-dyadic LP construction for independent certificate checks and live witnesses.
import inspect
from pathlib import Path
Path("/work/epigraph_lp.py").write_text('''import numpy as np
z=np.load("/work/source_weights.npz"); r=np.load("/work/reduced.npz"); qb=np.load("/work/lp_bounds.npz")
R,G,D=r["R"],r["G"],r["D"]
'''+inspect.getsource(setup))
print("exact certificates saved",len(records))
