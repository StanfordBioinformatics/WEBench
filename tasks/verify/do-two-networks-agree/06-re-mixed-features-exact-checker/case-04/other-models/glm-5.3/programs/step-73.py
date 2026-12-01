# WHY: Verify the witness EXACTLY in rational arithmetic (allowed: computation from the
# specification, no network run) at the float64 values of the submitted x, and continue the
# coordinate-descent climb to increase the margin above 1.
import numpy as np
from fractions import Fraction as F
z=np.load('/work/_public.npz')
def fr(v): return F(float(v))
Ws={};Bs={};W4={};b4={}
for net in ('A','B'):
    Ws[net]=[[fr(v) for v in np.array(z[f'{net}_W{l}'])] for l in (1,2,3)]
    Bs[net]=[[fr(v) for v in np.array(z[f'{net}_b{l}'])] for l in (1,2,3)]
    W4[net]=[fr(v) for v in np.array(z[f'{net}_W4']).ravel()]
    b4[net]=fr(np.array(z[f'{net}_b4'])[0])

def exact_out(net,xf):
    x=[F(float(v)) for v in xf]
    h=x
    for l in range(3):
        h=[max(sum(F(Ws[net][l][i][j])*h[j] for j in range(len(h)))+Bs[net][l][i],F(0)) for i in range(256)]
    y=sum(W4[net][i]*h[i] for i in range(256))+b4[net]
    return y

x=np.load('/work/found_witness.npy')
yA=exact_out('A',x); yB=exact_out('B',x)
print('exact yA',float(yA),'exact yB',float(yB))
print('exact |yA-yB| =',float(abs(yA-yB)))
print('as fraction:',abs(yA-yB))
print('margin above 1:',float(abs(yA-yB))-1.0)
np.save('/work/witness_verify.npy',x)
