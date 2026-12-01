# WHY: Produce exact rational global bounds and an LP optimality certificate from
# the weights, then save the certified optimizer and optimum without running the network.
import numpy as np, pickle, sympy as sp
from fractions import Fraction as F
from scipy.optimize import linprog

S=pickle.load(open("/work/symbolic.pkl","rb"))
B=pickle.load(open("/work/branch_lps.pkl","rb"))
defs=S["defs"]
def add(dst,src,c):
    for j,v in src.items():
        dst[j]=dst.get(j,F(0))+c*v
        if not dst[j]: del dst[j]
def abs_residual(expr):
    out={k:v for k,v in expr.items() if k<12}
    for j,v in expr.items():
        if j>=12:
            assert v<0 and all(k<12 for k in defs[j]["affine"])
            add(out,defs[j]["affine"],v/2)
    return out

inner=defs[34]["affine"].copy()
outer=defs[76]["affine"].copy()
a=outer.pop(34)
ri=abs_residual(inner);ro=abs_residual(outer)
print("Inner absolute-value residual:",ri)
print("Outer absolute-value residual:",ro)
assert set(ri)=={-1} and ri[-1]>0 and not ro
epsilon=ri[-1]  # Exact global bound on R34.
print("Exact upper bound on R34:",epsilon)
print("Needle height:",S["output"][76]*a*epsilon)

# Rational dual upper bounds for all four allegedly inactive output terms.
certs={}
for node in [56,80,81,82]:
    expr=defs[node]["affine"].copy()
    if 34 in expr:
        c34=expr.pop(34);assert c34>0
        expr[-1]=expr.get(-1,F(0))+c34*epsilon
    leaves=sorted(j for j in expr if j>=12)
    assert all(expr[j]<0 and all(k<12 for k in defs[j]["affine"]) for j in leaves)
    p=[expr.get(k,F(0)) for k in range(12)]
    beta=expr.get(-1,F(0))
    d=[-expr[j] for j in leaves]
    AA=[[defs[j]["affine"].get(k,F(0)) for k in range(12)] for j in leaves]
    bb=[defs[j]["affine"].get(-1,F(0)) for j in leaves]
    mat=np.c_[np.array(AA,dtype=float),-np.eye(len(leaves))]
    rhs=-np.array(bb,dtype=float)
    c=np.r_[-np.array(p,dtype=float),np.array(d,dtype=float)]
    res=linprog(c,A_ub=mat,b_ub=rhs,
                bounds=[(-1,1)]*12+[(0,None)]*len(leaves),method="highs")
    assert res.success
    lam=[min(di,max(F(0),F(round(-float(v)*2**32),2**32)))
         for di,v in zip(d,res.ineqlin.marginals)]
    residual=[p[k]-sum((lam[i]*AA[i][k] for i in range(len(leaves))),F(0))
              for k in range(12)]
    upper=beta-sum((l*t for l,t in zip(lam,bb)),F(0))+sum(map(abs,residual))
    assert upper<0
    print("Exact-certified preactivation upper bound, node",node,":",float(upper))
    certs[node]=dict(upper=upper,multipliers=lam,residual=residual)

# Exact primal and dual reconstruction for the winning concave branch LP.
expr=B[2]["expr"]; leaves=B[2]["leaves"]
def Q(v):
    v=F(v);return sp.Rational(v.numerator,v.denominator)
A=sp.Matrix([[Q(defs[j]["affine"].get(k,0)) for k in range(12)] for j in leaves])
bb=sp.Matrix([Q(defs[j]["affine"].get(-1,0)) for j in leaves])
p=sp.Matrix([Q(expr.get(k,0)) for k in range(12)])
d=sp.Matrix([-Q(expr[j]) for j in leaves])
assert A.shape==(12,12)
x=A.inv()*(-bb)
lam=A.T.inv()*p
assert all(-1<=v<=1 for v in x)
assert all(0<=lam[i]<=d[i] for i in range(12))
assert A*x+bb==sp.zeros(12,1)
assert A.T*lam==p
M=Q(expr.get(-1,0))-(lam.T*bb)[0]
baseline=Q(B[0]["expr"].get(-1,0))+sum(abs(Q(B[0]["expr"].get(k,0))) for k in range(12))
assert M>baseline
# The outer residual is zero, so branch 1 is bounded above by the baseline maximum.
print("Baseline/branch-1 upper bound:",baseline,float(baseline))
print("Exact optimizer:",list(x))
print("Exact maximum:",M)
print("Maximum float64:",repr(float(M)))
print("Smallest dual positivity/slack:",float(min(list(lam)+list(d-lam))))

xf=np.array([float(v) for v in x],dtype=np.float64)
np.savez("/work/answer.npz",maximiser=xf,maximum=np.array([float(M)],dtype=np.float64))
np.save("/work/certified_input.npy",xf[None,:])
pickle.dump(dict(inactive_certificates=certs,inner_residual=ri,outer_residual=ro,
                 x=x,dual=lam,maximum=M,baseline_bound=baseline),
            open("/work/exact_certificates.pkl","wb"))
