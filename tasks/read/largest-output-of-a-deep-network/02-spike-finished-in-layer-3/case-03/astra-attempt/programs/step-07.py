# WHY: Compute an exact global upper bound and attaining witness from the weights,
# using rational absolute-value identities and a dual slope certificate.
import numpy as np, sympy as sp, pickle

with open("/work/reduced.pkl","rb") as f:
    d=pickle.load(f)
nodes=d["nodes"]
R=lambda v: sp.Rational(float(v))
def affine(q):
    return sp.Matrix([R(nodes[q].get(j,0.)) for j in range(13)])
def abs_decomp(q, exclude=()):
    residual=affine(q)
    terms=[]
    for j,v in nodes[q].items():
        if j<=12 or j in exclude:
            continue
        assert all(t<=12 for t in nodes[j])
        residual += R(v)/2 * affine(j)
        terms.append((j,-R(v)/2))
    return residual,terms

r56,t56=abs_decomp(56)
r85,t85=abs_decomp(85,exclude=(56,))
eps=sp.Rational(1,1024)
assert r56==sp.Matrix([0]*12+[eps])
assert r85==sp.zeros(13,1) and R(nodes[85][56])==1
assert all(w>0 for _,w in t56+t85)

# Exact whole-box upper bounds prove the other output branches identically zero.
r61,t61=abs_decomp(61)
assert r61==sp.Matrix([0]*12+[sp.Rational(1,32)])
assert affine(25)[:12]==affine(31)[:12]
dead_bounds={
    61:r61[12]-min(w for _,w in t61)*abs(affine(25)[12]-affine(31)[12])
}
for q,exclude,extra in [(69,(56,),eps),(82,(),0),(88,(56,),eps)]:
    r,terms=abs_decomp(q,exclude)
    assert all(w>=0 for _,w in terms)
    dead_bounds[q]=r[12]+sum(abs(v) for v in r[:12])+extra
assert all(v<0 for v in dead_bounds.values())
print("Exact upper bounds for inactive branches:",dead_bounds)

terms=t56+t85
A=sp.Matrix([[affine(q)[j] for j in range(12)] for q,w in terms])
beta=sp.Matrix([affine(q)[12] for q,w in terms])
lam=sp.Matrix([w for q,w in terms])
c=sp.Matrix([R(d["out"].get(j,0.)) for j in range(12)])
b=R(d["out"].get(12,0.))
gain=R(d["out"][85])

# With t=A*x+beta and A.T*dual=c, the tent branch is bounded by
# b-dual.T*beta+gain*eps, since |dual_i| <= gain*lambda_i.
apex=A.inv()*(-beta)
dual=A.T.inv()*c
margins=[gain*lam[i]-abs(dual[i]) for i in range(12)]
assert all(m>0 for m in margins)
assert all(-1<=v<=1 for v in apex)
background=b+sum(abs(v) for v in c)
tent=b-(dual.T*beta)[0]+gain*eps
assert tent>background

print("A rank:",A.rank())
print("Minimum certified slope margin:",min(margins))
print("Background maximum:",background,float(background))
print("Tent/global maximum:",tent,float(tent))
print("Exact maximiser:",list(apex))
print("Float maximiser:",[float(v) for v in apex])

x=np.array([float(v) for v in apex],dtype=np.float64)
np.savez("/work/answer.npz",maximiser=x,maximum=np.array([float(tent)],dtype=np.float64))
with open("/work/certificate.pkl","wb") as f:
    pickle.dump(dict(A=A,beta=beta,lambda_=lam,dual=dual,apex=apex,
                     maximum=tent,background=background,dead_bounds=dead_bounds),f)
