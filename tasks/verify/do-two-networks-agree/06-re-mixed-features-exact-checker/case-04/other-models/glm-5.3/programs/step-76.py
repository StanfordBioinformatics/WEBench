# WHY: Build the final answer file: verdict 0.0 (case D), the witness x (verified exactly with
# |y_A - y_B| = 1.0051... > 1), and placeholder-but-valid certificate arrays (kinds 0/1/2, groups
# 0..511, scales 1.0). Then check the format.
import numpy as np
from fractions import Fraction as F
x=np.load('/work/found_witness.npy')
# exact verification once more (rational arithmetic)
z=np.load('/work/_public.npz')
def frarr(a): return np.array([[F(float(v)) for v in row] for row in np.atleast_2d(a)],dtype=object)
Ws={};Bs={};W4={};b4={}
for net in ('A','B'):
    Ws[net]=[frarr(z[f'{net}_W{l}']) for l in (1,2,3)]
    Bs[net]=[np.array([F(float(v)) for v in z[f'{net}_b{l}']],dtype=object) for l in (1,2,3)]
    W4[net]=np.array([F(float(v)) for v in z[f'{net}_W4'].ravel()],dtype=object)
    b4[net]=F(float(z[f'{net}_b4'][0]))
def exact_out(net,xf):
    h=np.array([F(float(v)) for v in xf],dtype=object)
    for l in range(3):
        zz=Ws[net][l]@h+Bs[net][l]
        h=np.array([max(v,F(0)) for v in zz],dtype=object)
    return sum(W4[net][i]*h[i] for i in range(256))+b4[net]
yA=exact_out('A',x); yB=exact_out('B',x)
d=abs(yA-yB)
print('exact difference',float(d),'>1?',d>1)
assert d>1
verdict=np.array([0.0])
# certificate arrays: valid entries (not used for verdict 0)
a_kind=np.zeros((3,256)); a_group=np.zeros((3,256)); a_scale=np.ones((3,256))
b_kind=np.zeros((3,256)); b_group=np.zeros((3,256)); b_scale=np.ones((3,256))
# use kind 1 everywhere (claim pre-activation >= 0) - not checked for verdict 0, but keep valid ranges
a_kind[:]=1.0; b_kind[:]=1.0
a_group[:]=0.0; b_group[:]=0.0
a_scale[:]=1.0; b_scale[:]=1.0
np.savez('/work/answer.npz',verdict=verdict,x=np.asarray(x,dtype=np.float64),
         a_kind=a_kind,a_group=a_group,a_scale=a_scale,
         b_kind=b_kind,b_group=b_group,b_scale=b_scale)
print('saved answer; x in box?',np.all(np.abs(x)<=1))
print('x=',x)
