# WHY: Verify exact dyadic LP feasibility certificates for positive lower bounds; finish the remaining pair exclusions.
import sys,numpy as np,scipy.sparse as sp
from scipy.optimize import linprog
sys.path.insert(0,"/work")
import region_analysis as ra

def exact_feasible_certificate(A,b,lb,ub,filename):
    # Obtain a strictly feasible LP witness, then verify its rounded dyadic
    # coordinates using integer linear-inequality arithmetic.
    eps=2.**-22
    res=linprog(np.zeros(A.shape[1]),A_ub=A,b_ub=b-eps,
                bounds=list(zip(lb+eps,ub-eps)),method="highs")
    assert res.success,res.message
    den=36
    xi=np.rint(res.x*2**den).astype(np.int64)
    adata,p=ra.intscale(A.data)
    Ai=A.copy();Ai.data=adata;Ai=Ai.astype(np.int64)
    bi=np.rint(b*2**p).astype(np.int64)
    assert np.all(bi/2.**p==b)
    # Guard integer products before doing the exact check.
    assert np.max(abs(Ai).astype(float)@abs(xi).astype(float))<2**62
    lhs=Ai@xi; rhs=bi*2**den
    assert np.all(lhs<=rhs)
    lbi=np.rint(lb*2**den).astype(np.int64)
    ubi=np.rint(ub*2**den).astype(np.int64)
    assert np.all(xi>=lbi) and np.all(xi<=ubi)
    np.savez(filename,primal_integer=xi,denominator_exponent=den,
             constraint_exponent=p,minimum_integer_slack=np.min(rhs-lhs))
    return True

thresholds={442:7.75,661:8.25,740:9.75,1462:8.25}
global_bounds=np.load("/work/certified_global_bounds.npz")
upper=dict(zip(global_bounds["rows"].tolist(),global_bounds["upper"].tolist()))
intervals={}
for j,threshold in thresholds.items():
    z=np.load(f"/work/maxdata_{j}.npz")
    A=sp.load_npz(f"/work/maxA_{j}.npz")
    A=sp.vstack([A,sp.csr_matrix((-z["obj"])[None,:])],format="csr")
    b=np.r_[z["b"],float(z["constant"])-threshold]
    exact_feasible_certificate(A,b,z["lb"],z["ub"],f"/work/exact_lower_{j}.npz")
    w=abs(ra.D["W3"][0,j])
    intervals[j]=(w*threshold,w*upper[j])
    print("row",j,"certified weighted-maximum interval",intervals[j])
for j in intervals:
    for k in intervals:
        if j<k:
            assert intervals[j][1]<intervals[k][0] or intervals[k][1]<intervals[j][0]

found=False
for n in range(17):
    reg={k:v for k,v in np.load(f"/work/region_{n}.npz").items()}
    up=ra.extremum(reg,263,True)
    if up>16.1:
        g=reg["GI"][263]/2.**(ra.pa+ra.pc)
        A=sp.vstack([sp.csr_matrix(reg["A"]),sp.csr_matrix((-g[:12])[None,:])],format="csr")
        b=np.r_[reg["b"],g[12]-16.]
        exact_feasible_certificate(A,b,ra.D["lo"],ra.D["hi"],"/work/twin_positive_certificate.npz")
        print("cancellation twins: certified maximum >= 16 on region",n)
        found=True;break
assert found
state=ra.load_status()
state["second_ruled"][list(thresholds)]=True
np.savez("/work/proof_status.npz",**state)
print("first-layer pairs remaining",np.count_nonzero(state["pairs"])//2)
print("first-layer singleton/mixed candidates",np.flatnonzero(~state["mixed_ruled"]).tolist())
print("second-layer remaining",np.flatnonzero(~state["second_ruled"]).tolist())
print("integer coefficient scales",ra.pa,ra.pc,"max original integer coefficient",np.max(abs(ra.CI)))
