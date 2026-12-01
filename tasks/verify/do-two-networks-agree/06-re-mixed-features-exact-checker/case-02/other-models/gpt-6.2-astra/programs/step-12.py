# WHY: Save the pass-2 counterexample and bound its possible floating-point output error using input-independent layer norms.
import numpy as np
from fractions import Fraction as Q
x=np.load('/work/ext1.npy')[1].astype(np.float64)
assert x.shape==(16,) and np.all(abs(x)<=1)
ans={'verdict':np.array([0.]),'x':x}
for n in 'ab':
    ans[n+'_kind']=np.zeros((3,256),dtype=np.float64)
    ans[n+'_group']=np.zeros((3,256),dtype=np.float64)
    ans[n+'_scale']=np.ones((3,256),dtype=np.float64)
np.savez('/work/answer.npz',**ans)
p=np.load('/work/pass_2.npz')
print("Pass file keys",p.files)
print("Witness",x.tolist())

errs={}
u=Q(1,2**53)
for n in 'AB':
    M=Q(1); E=Q(0)
    d=max(t.as_integer_ratio()[1] for t in x)
    for l in range(1,5):
        w=W[f'{n}_W{l}']; b=W[f'{n}_b{l}']
        den=max(t.as_integer_ratio()[1] for t in np.r_[w.ravel(),b])
        d*=den
        wnorm=Q(int(np.abs(np.rint(w*den).astype(np.int64)).sum(axis=1).max()),den)
        bnorm=Q(int(np.abs(np.rint(b*den).astype(np.int64)).max()),den)
        # Uniform infinity-norm magnitude bound M, before or after the ReLU.
        M=wnorm*M+bnorm
        # Dot product with bias uses at most 2*fan_in+2 elementary roundings.
        k=2*w.shape[1]+2; gamma=k*u/(1-k*u)
        E=wnorm*E+gamma*(M+wnorm*E)
    errs[n]=E
    print(n,"magnitude bound",float(M),"roundoff bound",float(E),"smallest nonzero arithmetic quantum at least 2^-",d.bit_length()-1)
if 'net_a__outputs' in p and 'net_b__outputs' in p:
    gap=abs(Q(float(p['net_a__outputs'][1,0]))-Q(float(p['net_b__outputs'][1,0])))
    print("measured gap",float(gap),"gap minus both roundoff bounds",float(gap-sum(errs.values())))
