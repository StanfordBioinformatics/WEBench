# WHY: Verify exact rational primal LP certificates for positive preactivation, without evaluating a network.
import sys, json, numpy as np, sympy as sp
from scipy.optimize import linprog
from scipy.linalg import qr
from sympy.polys.matrices import DomainMatrix
sys.path.insert(0,"/work")
from epigraph_lp import setup
z=np.load("/work/source_weights.npz")
previous=json.load(open("/work/exact_row_bounds.json"))
live=[5,31,57,69,88,171,183]
certs=[]
K=2**20
def integerize(a):
    a=np.asarray(a)
    assert np.all(a*K==np.rint(a*K))
    return np.rint(a*K).astype(np.int64)
for j in live:
    bits=previous[str(j)]["max_case"]
    c,d,A,b,lower,upper=setup(j,bits)
    res=linprog(-c,A_ub=A,b_ub=b,bounds=list(zip(lower,upper)),method="highs")
    assert res.success
    ia=np.flatnonzero(res.ineqlin.residual<1e-7)
    il=np.flatnonzero(res.lower.residual<1e-7)
    iu=np.flatnonzero(res.upper.residual<1e-7)
    eye=np.eye(len(c))
    active=np.r_[A[ia],eye[il],eye[iu]]
    rhs=np.r_[b[ia],lower[il],upper[iu]]
    _, rr, piv=qr(active.T,pivoting=True,mode="economic")
    n=len(c); assert abs(rr[n-1,n-1])>1e-10
    mat=sp.Matrix(integerize(active[piv[:n]]).tolist())
    vec=sp.Matrix(integerize(rhs[piv[:n]]).tolist())
    num,den=DomainMatrix.from_Matrix(mat).solve_den(DomainMatrix.from_Matrix(vec))
    num=num.to_Matrix(); den=int(den)
    if den<0: num=-num; den=-den
    # Exact feasibility and a strictly positive objective are sufficient:
    # negative-hinge epigraph variables can only lower the true preactivation.
    Am=sp.Matrix(integerize(A).tolist()); bm=sp.Matrix(integerize(b).tolist())
    assert all(t<=0 for t in Am*num-bm*den)
    assert all(K*num[k]>=int(integerize(lower)[k])*den for k in range(n))
    assert all(K*num[k]<=int(integerize(upper)[k])*den for k in range(n))
    cn=integerize(c)
    objective=sp.Rational(sum(int(cn[k])*num[k] for k in range(n))+int(integerize(d))*den,K*den)
    assert objective>0
    assert z["W3"][0,j]>0
    certs.append({"row":j,"bits":bits,"objective":str(objective),
                  "numerators":[str(t) for t in num],"denominator":str(den)})
    print("row",j,"certified positive lower witness",float(objective),"output weight",z["W3"][0,j])
json.dump(certs,open("/work/live_certificates.json","w"))
st=np.load("/work/region_state.npz"); ss=st["ss"].copy()
for j in live: ss[j,:]=False; ss[:,j]=False
print("remaining second-only silent-set candidates",np.argwhere(ss).tolist())
np.save("/work/final_second_candidates.npy",ss)
