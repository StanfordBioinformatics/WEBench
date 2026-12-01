# WHY: Certify global negativity using exact integer weak-duality bounds for every positive-hinge branch.
import numpy as np,itertools,pickle
from scipy.optimize import linprog
D=np.load('/work/source_arrays.npz'); R=np.load('/work/reduced.npz')
B,E,T=R['base'],R['E'],R['T']; lo,hi=D['lo'],D['hi']
u=np.maximum(B[:,:12],0)@hi+np.minimum(B[:,:12],0)@lo+B[:,-1]
S=65536; Q=2**24
def ints(a):
    a=np.asarray(a)
    assert np.all(a*S==np.rint(a*S))
    return np.rint(a*S).astype(np.int64).astype(object)
certificates=[]
dead=[35,71,95,105,119]
for j in dead:
    pos=np.flatnonzero(E[j]>0); neg=np.flatnonzero(E[j]<0)
    maxnum=None
    for bits in itertools.product([0,1],repeat=len(pos)):
        f=T[j].copy()
        if len(pos): f+=(E[j,pos]*np.array(bits))@B[pos]
        a=np.r_[f[:12],E[j,neg]]
        au=[]; bu=[]
        for n,g in enumerate(neg):
            row=np.zeros(len(a)); row[:12]=B[g,:12]; row[12+n]=-1
            au.append(row); bu.append(-B[g,-1])
        for g,bit in zip(pos,bits):
            sign=1-2*bit
            row=np.zeros(len(a)); row[:12]=sign*B[g,:12]
            au.append(row); bu.append(-sign*B[g,-1])
        au=np.asarray(au); bu=np.asarray(bu)
        lower=np.r_[lo,np.zeros(len(neg))]
        upper=np.r_[hi,np.maximum(0,u[neg])]
        res=linprog(-a,A_ub=au,b_ub=bu,bounds=list(zip(lower,upper)),method='highs')
        assert res.success
        lam=np.rint(np.maximum(0,-res.ineqlin.marginals)*Q).astype(np.int64).astype(object)
        Ai,bi,ai,li,ui=map(ints,[au,bu,a,lower,upper])
        ci=int(ints(f[-1]))
        residual=ai*Q-Ai.T@lam
        numerator=ci*S*Q+int(lam@bi)*S+sum(np.maximum(residual*li,residual*ui))
        denominator=S*S*Q
        assert numerator<0
        maxnum=numerator if maxnum is None else max(maxnum,numerator)
        certificates.append(dict(row=j,bits=bits,lambda_numerator=lam,
                                 lambda_denominator=Q,upper_numerator=numerator,
                                 upper_denominator=denominator))
    print('row',j,'exact certified upper bound <=',float(maxnum/denominator),
          'all branches strictly negative')
with open('/work/dead_certificates.pkl','wb') as f: pickle.dump(certificates,f)
F=np.c_[D['W1'],D['b1']]
assert np.array_equal(F[79],2*F[93])
assert np.array_equal(D['W2'][:,93],-2*D['W2'][:,79])
print('Exact silent pair: h1[79] = 2*h1[93], and W2[:,93] = -2*W2[:,79].')
