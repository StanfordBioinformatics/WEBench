# WHY: Turn the dead-unit LP bounds into exact rational upper certificates and audit dyadic arithmetic.
import numpy as np, itertools
from fractions import Fraction as Q
from scipy.optimize import linprog
D=np.load('/work/source_weights.npz'); K=np.load('/work/canonical.npz')
T=K['T']; C=K['C']; E=K['E']
def q(v): return Q.from_float(float(v))
def integer_form(a):
    a=np.asarray(a)
    den=max(float(v).as_integer_ratio()[1] for v in a.ravel())
    scaled=a*den
    assert np.all(scaled==np.rint(scaled))
    return scaled.astype(np.int64),int(den)
F=np.c_[D['W1'],D['b1']]
Vi,vd=integer_form(D['W2']); Fi,fd=integer_form(F)
rd=vd*fd
Bscaled=D['b2']*rd
assert np.all(Bscaled==np.rint(Bscaled))
maxri=0
for n in range(19):
    H=np.load('/work/region%d.npz'%n); act=H['active']; R=H['R']
    Ri=Vi[:,act]@Fi[act]
    Ri[:,-1]+=Bscaled.astype(np.int64)
    assert np.array_equal(R*rd,Ri)
    maxri=max(maxri,int(np.max(abs(Ri))))
shiftbound=2*int(np.max(abs(Vi)))*int(np.max(abs(Fi)))
assert (maxri+shiftbound)**2 < 2**53
print('exact region coefficient denominator',rd)
print('worst cross-product integer bound',(maxri+shiftbound)**2,'< 2^53')
# Confirm the canonical representation's matrix products exactly in integer arithmetic.
Mi,md=integer_form(K['M']); Ni,nd=integer_form(K['N'])
assert np.array_equal(C*(vd*md),Vi@Mi)
Ec=Vi@Ni
Ec[:,-1]+=(D['b2']*(vd*nd)).astype(np.int64)
assert np.array_equal(E*(vd*nd),Ec)
assert np.array_equal(F[88],F[183])
assert np.array_equal(D['W2'][:,88],-D['W2'][:,183])
targets=[25,40,82,100,180]
certs=[]; summary=[]
for j in targets:
    pos=np.flatnonzero(C[j]>0); neg=np.flatnonzero(C[j]<0)
    bestbound=None
    for bits in itertools.product([0,1],repeat=len(pos)):
        use=pos[np.array(bits,dtype=bool)]
        affine=E[j]+C[j,use]@T[use]
        obj=np.r_[affine[:12],C[j,neg]]
        res=linprog(-obj,A_ub=np.c_[T[neg,:12],-np.eye(len(neg))],b_ub=-T[neg,-1],
                    bounds=list(zip(D['lo'],D['hi']))+list(zip(np.zeros(len(neg)),K['tu'][neg])),
                    method='highs')
        assert res.success
        lam=np.maximum(-res.ineqlin.marginals,0)
        lq=[q(v) for v in lam]
        bound=q(affine[-1])-sum(lq[t]*q(T[g,-1]) for t,g in enumerate(neg))
        for k in range(12):
            residual=q(affine[k])-sum(lq[t]*q(T[g,k]) for t,g in enumerate(neg))
            bound+=residual*q(D['hi'][k] if residual>=0 else D['lo'][k])
        for t,g in enumerate(neg):
            residual=q(C[j,g])+lq[t]
            if residual>0: bound+=residual*q(K['tu'][g])
        assert bound<0
        if bestbound is None or bound>bestbound: bestbound=bound
        full=np.zeros(len(T)); full[neg]=lam
        certs.append((j,bits,full,bound))
    summary.append((j,float(bestbound),2**len(pos)))
print('rationally certified global upper bounds (index, bound, branches):',summary)
np.savez('/work/dead_certificates.npz',
         units=np.array([v[0] for v in certs]),
         masks=np.array([''.join(map(str,v[1])) for v in certs]),
         duals=np.array([v[2] for v in certs]),
         bound_numerators=np.array([str(v[3].numerator) for v in certs]),
         bound_denominators=np.array([str(v[3].denominator) for v in certs]))
