# WHY: Certify inactivity with exact rational dual bounds and verify all activation-region affine coefficients by integer weight products.
import numpy as np,glob,json
from fractions import Fraction as F
from itertools import product
from scipy.optimize import linprog
from scipy.sparse import csr_matrix,hstack,eye,vstack
w=np.load("/work/source_weights.npz");c=np.load("/work/canonical.npz")
R,A,D=[c[k] for k in ["R","A","D"]]
dead=[183,196,252,695]
certificates={}
for j in dead:
    pos=np.flatnonzero(A[j]>0);neg=np.flatnonzero(A[j]<0)
    base=hstack([csr_matrix(R[neg,:12]),-eye(len(neg))],format="csr")
    cases=[]
    for bits0 in product([0,1],repeat=len(pos)):
        bits=np.array(bits0);sign=1-2*bits;sel=pos[bits==1]
        aff=D[j]+A[j,sel]@R[sel]
        extra=hstack([csr_matrix(sign[:,None]*R[pos,:12]),csr_matrix((len(pos),len(neg)))],format="csr")
        mat=vstack([base,extra],format="csr")
        rhs=np.r_[-R[neg,-1],-sign*R[pos,-1]]
        obj=np.r_[aff[:12],A[j,neg]]
        result=linprog(-obj,A_ub=mat,b_ub=rhs,
                       bounds=list(zip(w["lo"],w["hi"]))+list(zip(np.zeros(len(neg)),c["U"][neg])),
                       method="highs")
        assert result.success
        nums=np.maximum(0,np.rint(-result.ineqlin.marginals*2**24).astype(np.int64))
        lam=[F(int(z),2**24) for z in nums]
        ln,lp=lam[:len(neg)],lam[len(neg):]
        residual=[F(float(v)) for v in aff[:12]]
        bound=F(float(aff[-1]))
        for k,g in enumerate(neg):
            bound-=ln[k]*F(float(R[g,-1]))
            for d in range(12):residual[d]-=ln[k]*F(float(R[g,d]))
        for k,g in enumerate(pos):
            bound-=lp[k]*int(sign[k])*F(float(R[g,-1]))
            for d in range(12):residual[d]-=lp[k]*int(sign[k])*F(float(R[g,d]))
        for d,r in enumerate(residual):
            bound+=r*F(float(w["hi"][d] if r>=0 else w["lo"][d]))
        for k,g in enumerate(neg):
            rr=F(float(A[j,g]))+ln[k]
            if rr>0:bound+=rr*F(float(c["U"][g]))
        assert bound<0
        cases.append({"bits":list(bits0),"upper":str(bound),"dual_numerators":nums.tolist()})
    worst=max(F(case["upper"]) for case in cases)
    print("exact certified global upper",j,str(worst),"approximately",float(worst))
    certificates[str(j)]=cases
with open("/work/inactivity_certificates.json","w") as f:json.dump(certificates,f)
def integral_scale(a):
    for e in range(31):
        b=a*2**e
        if np.array_equal(b,np.rint(b)):
            return e,np.rint(b).astype(np.int64)
    raise AssertionError
Z=np.c_[w["W1"],w["b1"]]
ez,iz=integral_scale(Z);ew,iw=integral_scale(w["W2"]);eb,ib=integral_scale(w["b2"])
assert ew+ez>=eb
# Conservative integer-product overflow check.
assert int(np.max(np.abs(iw)))*int(np.max(np.abs(iz)))*768<2**62
paths=sorted(set(glob.glob("/work/region0.npz")+glob.glob("/work/region_g*.npz")+glob.glob("/work/region_positive_*.npz")))
for path in paths:
    reg=np.load(path);branch=reg["branch"]
    active=np.where(c["scale"]>0,branch[c["inds"]],1-branch[c["inds"]]).astype(bool)
    exact=iw[:,active]@iz[active]
    exact[:,-1]+=ib*2**(ew+ez-eb)
    assert np.array_equal(exact/(2.**(ew+ez)),reg["T"]),path
print("integer-verified activation-region coefficient matrices",len(paths))
assert np.array_equal(w["W2"][366],2*w["W2"][249])
assert w["b2"][366]==2*w["b2"][249]
assert w["W3"][0,249]+2*w["W3"][0,366]==0
state=np.load("/work/candidate_state.npz")
assert not state["fp"].any() and not state["mixed"].any()
assert np.array_equal(np.where(~state["positive"])[0],dead)
expected={(i,k) for i,k in __import__("itertools").combinations(dead,2)}|{(249,366)}
assert set(map(tuple,np.argwhere(state["sp"])))==expected
answer=np.zeros(1536,dtype=np.float64)
answer[768+np.array(dead+[249,366])]=1.0
np.savez("/work/answer.npz",removable=answer)
print("removable hidden units",np.flatnonzero(answer).tolist())
