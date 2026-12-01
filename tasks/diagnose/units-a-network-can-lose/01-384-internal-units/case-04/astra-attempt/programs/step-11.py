# WHY: Turn LP duals into exact rational upper-bound certificates for all sign branches of the four dead units.
import numpy as np, itertools, json
from fractions import Fraction as F
from scipy.optimize import linprog
z=np.load('/work/source_weights.npz'); c=np.load('/work/canonical.npz'); rr=np.load('/work/relaxation.npz')
C,D,R=c['C'],c['D'],c['R']; lo,hi=z['lo'],z['hi']
def frac(v): return F(float(v))
certificates={}
for j in [18,57,66,71]:
    pos=np.flatnonzero(C[j]>0); neg=np.flatnonzero(C[j]<0)
    records=[]; infeas=[]
    for bits in itertools.product([0,1],repeat=len(pos)):
        aff=D[j].copy()
        for k,v in zip(pos,bits):
            if v: aff+=C[j,k]*R[k]
        n=12+len(neg); A=[]; b=[]
        for k,v in zip(pos,bits):
            row=np.zeros(n);row[:12]=(-1 if v else 1)*R[k,:12]
            A.append(row);b.append((1 if v else -1)*R[k,-1])
        for t,k in enumerate(neg):
            row=np.zeros(n);row[:12]=R[k,:12];row[12+t]=-1
            A.append(row);b.append(-R[k,-1])
        bounds=np.array(list(zip(lo,hi))+[(0,float(rr['u'][k])) for k in neg])
        obj=np.r_[aff[:12],C[j,neg]]
        res=linprog(-obj,A_ub=A,b_ub=b,bounds=bounds,method='highs')
        if res.status==2:
            infeas.append(bits);continue
        assert res.success
        # Any nonnegative dual vector gives a bound; all residual coefficients
        # are bounded using the exact finite variable bounds.
        mu=[F(max(0,int(round(-v*2**32))),2**32) for v in res.ineqlin.marginals]
        residual=[frac(v) for v in obj]
        upper=frac(aff[-1])
        for m,row,bv in zip(mu,A,b):
            upper+=m*frac(bv)
            for k in np.flatnonzero(row):
                residual[k]-=m*frac(row[k])
        for k,coef in enumerate(residual):
            upper+=coef*frac(bounds[k,1 if coef>=0 else 0])
        assert upper<0,(j,bits,float(upper))
        records.append({"bits":bits,"upper_n":upper.numerator,"upper_d":upper.denominator,
                        "mu_n":[m.numerator for m in mu],"mu_d":[m.denominator for m in mu]})
    certificates[str(j)]={"branches":records,"infeasible":infeas}
    print("row",j,"certified branches",len(records),"infeasible",len(infeas),
          "largest exact upper",float(max(F(t['upper_n'],t['upper_d']) for t in records)),flush=True)
with open('/work/dead_exact_certificates.json','w') as f: json.dump(certificates,f)
print("equal raw rows for pair",np.array_equal(z['W2'][55],z['W2'][191]),
      "equal biases",z['b2'][55]==z['b2'][191],"output sum",z['W3'][0,55]+z['W3'][0,191])
print("canonical pair identities",np.array_equal(C[55],C[191]),np.array_equal(D[55],D[191]))
