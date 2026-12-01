# WHY: Bound numerical magnitudes over the whole input box and prepare validation-only inputs.
import numpy as np, hashlib
A=np.load('/work/answer.npz')
upper=np.full(3,100.,dtype=np.float64)
for layer in ['c1','c2','c3','c4']:
    w=A[layer+'_w'];b=A[layer+'_b']
    # Absolute-sum bound, inflated for float32 rounding; not a point evaluation.
    upper=2*(np.abs(w).sum((2,3))@upper+np.abs(b))
    print(layer,'conservative absolute bound',float(upper.max()))
upper=np.repeat(upper,64)
for layer in ['f1','f2']:
    upper=2*(np.abs(A[layer+'_w'])@upper+np.abs(A[layer+'_b']))
    print(layer,'conservative absolute bound',float(upper.max()))
assert upper.max()<np.finfo(np.float32).max/1e6

probes=np.zeros((8,3,64,64),dtype=np.float32)
probes[1]=-2
probes[2]=2
v=np.linspace(-2,2,64,dtype=np.float32)
probes[3,0]=v[None,:]
probes[3,1]=v[:,None]
probes[3,2]=-v[None,:]
yy,xx=np.indices((64,64))
for c in range(3):
    probes[4,c]=2*((xx//(2+c)+yy//(2+c))%2)-1
probes[5]=np.random.default_rng(2026).uniform(-2,2,(3,64,64))
probes[6]=100
probes[7]=-100
np.save('/work/validation_inputs.npy',probes)
print('Validation probes saved; no network evaluated in this code block.')
print('sha256',hashlib.sha256(open('/work/answer.npz','rb').read()).hexdigest())
