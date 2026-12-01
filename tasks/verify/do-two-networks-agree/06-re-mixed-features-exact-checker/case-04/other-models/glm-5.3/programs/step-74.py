# WHY: Verify the witness EXACTLY in rational arithmetic (allowed: computation from the
# specification, no network run) at the float64 values of the submitted x, using numpy vectorized
# Fraction arithmetic.
import numpy as np
from fractions import Fraction as F
z=np.load('/work/_public.npz')
def frarr(a): return np.array([[F(float(v)) for v in row] for row in np.atleast_2d(a)],dtype=object)
Ws={};Bs={};W4={};b4={}
for net in ('A','B'):
    Ws[net]=[frarr(z[f'{net}_W{l}']) for l in (1,2,3)]
    Bs[net]=[np.array([F(float(v)) for v in z[f'{net}_b{l}']],dtype=object) for l in (1,2,3)]
    W4[net]=np.array([F(float(v)) for v in z[f'{net}_W4'].ravel()],dtype=object)
    b4[net]=F(float(z[f'{net}_b4'][0]))

def exact_out(net,xf):
    x=np.array([F(float(v)) for v in xf],dtype=object)
    h=x
    for l in range(3):
        zz=Ws[net][l]@h+Bs[net][l]
        h=np.array([max(v,F(0)) for v in zz],dtype=object)
    return sum(W4[net][i]*h[i] for i in range(256))+b4[net]

x=np.load('/work/found_witness.npy')
yA=exact_out('A',x); yB=exact_out('B',x)
print('exact yA',float(yA),'exact yB',float(yB))
d=abs(yA-yB)
print('exact |yA-yB| =',float(d))
print('fraction:',d)
print('margin above 1:',float(d)-1.0)
