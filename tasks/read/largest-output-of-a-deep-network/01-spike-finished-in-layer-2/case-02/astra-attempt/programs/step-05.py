# WHY: Solve the globally reduced optimization problem and prove its optimum with exact rational certificates.
import numpy as np, sympy as S, pickle
D=np.load("/work/source_weights.npz")
R=np.load("/work/reduced.npz")
with open("/work/groups.pkl","rb") as f: G=pickle.load(f)
def rat(v):
    n,d=float(v).as_integer_ratio()
    return S.Rational(n,d)
A={k:S.Matrix([[rat(v) for v in row] for row in D[f"W{k}"]]) for k in range(1,8)}
b={k:S.Matrix([rat(v) for v in D[f"b{k}"]]) for k in range(1,8)}
c=A[7]; beta=b[7][0]
for k in range(6,0,-1):
    nxt=S.zeros(1,A[k].cols)
    for g in G[k]:
        i=g[0][0]
        cp=sum((c[j]*rat(s) for j,s in g if s>0),S.Rational(0))
        cm=sum((c[j]*rat(-s) for j,s in g if s<0),S.Rational(0))
        if cp+cm==0:
            nxt+=cp*A[k][i,:];beta+=cp*b[k][i]
        elif len(g)==1 and k>=3 and all(v>=0 for v in A[k][i,:]) and b[k][i]>=0:
            nxt+=cp*A[k][i,:];beta+=cp*b[k][i]
        else:
            assert k==2 and i==1 and cm==0
            amp=cp; nc=A[k][i,:]; nb=b[k][i]
    c=nxt
na=S.zeros(1,12); nconst=nb
rows=[]; shifts=[]; penalties=[]
for g in G[1]:
    i=g[0][0]
    cp=sum((nc[j]*rat(s) for j,s in g if s>0),S.Rational(0))
    cm=sum((nc[j]*rat(-s) for j,s in g if s<0),S.Rational(0))
    lin=(cp-cm)/2; ab=(cp+cm)/2
    na+=lin*A[1][i,:];nconst+=lin*b[1][i]
    if ab:
        rows.append(list(A[1][i,:]));shifts.append(b[1][i]);penalties.append(-ab)
assert na==S.zeros(1,12) and amp>0 and all(p>0 for p in penalties)
Q=S.Matrix(rows); d=S.Matrix(shifts); p=S.Matrix(penalties)
assert c==S.Matrix([[rat(v) for v in R["base_a"]]])
assert beta==rat(R["base_b"]) and amp==rat(R["amp"])
assert Q==S.Matrix([[rat(v) for v in row] for row in R["abs_A"]])
assert d==S.Matrix([rat(v) for v in R["abs_b"]])
assert p==S.Matrix([rat(-v) for v in R["abs_t"]])
# Exact primal and dual witnesses for the tent-branch optimization.
xstar=Q.inv()*(-d)
lam=Q.T.inv()*c.T
assert all(-1<=v<=1 for v in xstar)
assert Q.T*lam==c.T
slacks=[amp*p[i]-abs(lam[i]) for i in range(len(p))]
assert all(v>=0 for v in slacks)
# For all x, tent branch <= beta+c*xstar+amp*nconst by the dual inequality.
tent_bound=beta+(c*xstar)[0]+amp*nconst
# The other branch is affine on the entire box.
affine_bound=beta+sum(abs(v) for v in c)
assert tent_bound>affine_bound
print("Exact reduction verified.")
print("maximiser (rational):",list(xstar))
print("maximiser (float64):",[float(v) for v in xstar])
print("Tent-branch certified optimum:",tent_bound,"=",float(tent_bound))
print("Affine-branch certified maximum:",affine_bound,"=",float(affine_bound))
print("Minimum dual slack:",min(slacks),"=",float(min(slacks)))
print("Dual multipliers:",[float(v) for v in lam])
np.savez("/work/answer.npz",
         maximiser=np.array([float(v) for v in xstar],dtype=np.float64),
         maximum=np.array([float(tent_bound)],dtype=np.float64))
with open("/work/certificate.txt","w") as f:
    f.write(f"xstar={list(xstar)}\nM={tent_bound}\naffine_bound={affine_bound}\n")
    f.write(f"Q={Q}\nd={d}\np={p}\nbase_c={c}\nbase_b={beta}\namp={amp}\n")
    f.write(f"dual={lam}\nslacks={slacks}\n")
