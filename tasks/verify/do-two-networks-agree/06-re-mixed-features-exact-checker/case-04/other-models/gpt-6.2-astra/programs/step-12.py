# WHY: Save the pass-1 counterexample and bound forward roundoff using whole-box absolute-coefficient radii.
import numpy as np
from fractions import Fraction as Q
x=np.load('/work/top_gap_pts.npy')[3].copy()
p=np.load('/work/pass_1.npz')
print('pass keys',p.files)
ans={'verdict':np.zeros(1),'x':x}
for n in 'ab':
    for field in ['kind','group','scale']:
        ans[f'{n}_{field}']=np.full((3,256),float(field=='scale'))
assert np.isfinite(x).all() and np.max(np.abs(x))<=1.
np.savez('/work/answer.npz',**ans)
dx=max(float(v).as_integer_ratio()[1] for v in x)
print('witness',x.tolist(),'max denominator power',dx.bit_length()-1)
for n in 'AB':
    # Common-denominator integer radii for every unit, using |x_i|<=1,
    # R_l = abs(W_l) R_(l-1) + abs(b_l). These bound absolute summand totals.
    rn=np.ones(16,dtype=object)
    den=1; steps=0
    for l in range(1,5):
        w,b=W[f'{n}_W{l}'],W[f'{n}_b{l}']
        d=max(float(v).as_integer_ratio()[1] for t in (w,b) for v in np.unique(t))
        wi=(abs(w)*d).astype(np.int64).astype(object)
        bi=(abs(b)*d).astype(np.int64).astype(object)
        rn=wi@rn+bi*den
        den*=d
        steps+=2*w.shape[1]+2
        print(n,l,'max absolute radius',float(Q(max(rn),den)))
    # Each affine layer has at most 2*width+2 scalar rounding operations on a path.
    # Cumulative multiplicative envelope (1+2^-53)^steps <= 1/(1-steps*2^-53).
    error=Q(rn[0],den)*Q(steps,2**53-steps)
    print(n,'rounding error bound',float(error),'max possible dyadic denominator exponent for calculations on witness grid',(dx*den).bit_length()-1)
