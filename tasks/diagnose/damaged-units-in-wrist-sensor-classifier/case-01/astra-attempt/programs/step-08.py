# WHY: Decode the uniquely reconstructed initialization and identify rows lacking the source model's initialization fingerprint.
import numpy as np
from scipy.fft import dct
e=np.load('/work/rng_echelon.npz');A=e['A'];p=e['pivots']
x=np.zeros(312,dtype=np.uint64)
for r in range(len(p)-1,-1,-1):
    bit=int(A[r,-1])^(int(np.bitwise_xor.reduce(A[r,:312]&x)).bit_count()&1)
    if bit:x[p[r]//64]|=np.uint64(1)<<np.uint64(p[r]%64)
state=x.view(np.uint32).copy()
rng=np.random.RandomState()
rng.set_state(('MT19937',state,0,0,0.0))
raw=rng.randint(0,2**32,size=80564,dtype=np.uint32)
o=np.load('/work/rng_observations.npz')
print('Definite exact matches',np.mean((raw[o['positions']]&0xffffff)==o['values']))
print('Extra first 200 fingerprint matches',np.mean((raw[o['extra_positions'][:200]]&0xffffff)==o['extra_values'][:200]))
np.save('/work/init_raw.npy',raw);np.save('/work/init_state.npy',state)
z=np.load('/work/source.npz');out={};off=0
u=(raw&0xffffff).astype(np.float64)/2**24
for layer in range(1,5):
    lim=np.float32(1/np.sqrt(z[f'W{layer}'].shape[1]))
    for key in [f'W{layer}',f'b{layer}']:
        n=z[key].size
        out[key]=((u[off:off+n]*2-1)*lim).astype(np.float32).astype(np.float64).reshape(z[key].shape)
        off+=n
np.savez('/work/init.npz',**out)
np.set_printoptions(precision=5,suppress=True,linewidth=180)
for key in z.files:
    print(key,'initialization match fraction',np.mean(np.abs(z[key]-out[key])<1e-8))
D=z['W1']-out['W1']
print('Rows: initial cosine, change norm, high-DCT-change norm, bias_init, bias_final')
for j in range(12):
    ci=np.dot(z['W1'][j],out['W1'][j])/np.linalg.norm(z['W1'][j])/np.linalg.norm(out['W1'][j])
    dc=dct(D[j].reshape(2,48),norm='ortho')
    print(j,ci,np.linalg.norm(D[j]),np.linalg.norm(dc[:,12:]),out['b1'][j],z['b1'][j])
print('Initial W1 first 6 DCT coefficients')
print(dct(out['W1'].reshape(12,2,48),axis=-1,norm='ortho')[:,:,:6])
# Attempt to invert the preceding twist and recognize standard seeded initialization.
st=state.copy()
for i in range(623,-1,-1):
    q=int(st[i]^st[(i+397)%624])
    y=((q^(0x9908b0df if q>>31 else 0))<<1)&0xffffffff
    y|=q>>31
    st[i]=np.uint32((int(st[i])&0x7fffffff)|(y&0x80000000))
    k=(i+1)%624
    st[k]=np.uint32((int(st[k])&0x80000000)|(y&0x7fffffff))
v=((int(st[1])-1)*pow(1812433253,-1,2**32))%2**32
seed=v^(v>>30)
expected=np.random.RandomState(seed).get_state()[1]
print('Possible seed',seed,'seeded-state matches indices 1 onward',np.mean(st[1:]==expected[1:]))
