# WHY: Test and recover a PRNG initialization fingerprint from unchanged stored weights; no network evaluations.
import numpy as np, time
from scipy.fft import dct
z=np.load('/work/source.npz')
np.set_printoptions(precision=5,suppress=True,linewidth=180)
a=z['W1']
for j in range(12):
    c=dct(a[j].reshape(2,48),norm='ortho')
    print('row',j,'bias',z['b1'][j],'DCT first 6',c[:,:6],
          'high-frequency norm',np.linalg.norm(c[:,12:]))
print('W2 means',z['W2'].mean(axis=0))
print('W2 bias projections',z['W2'].T@z['b2'])
r=z['W3'][186]
print('W3 row186 uniform grid exact fraction',np.mean(r*2**27==np.round(r*2**27)))
print('W4 column186 grid exact fraction',np.mean(z['W4'][:,186]*2**27==np.round(z['W4'][:,186]*2**27)))
offset=12*96+12+256*12+256+186*256
print('offset',offset)
target=np.rint((r[:4]+.0625)*2**27).astype(np.uint32)
print('target low24',target)
t=time.time()
matches=[]
for seed in range(10000):
    raw=np.random.RandomState(seed).randint(0,2**32,size=offset+4,dtype=np.uint32)
    if np.all((raw[-4:] & 0xffffff)==target):
        matches.append(seed)
        print('EXACT SEED MATCH',seed)
        break
print('matches',matches,'seconds',time.time()-t)
if matches:
    seed=matches[0]
    raw=np.random.RandomState(seed).randint(0,2**32,size=sum(z[k].size for k in z.files),dtype=np.uint32)
    u=(raw & 0xffffff).astype(np.float64)/2**24
    out={}; off=0
    for layer in range(1,5):
        lim=1/np.sqrt(z[f'W{layer}'].shape[1])
        for key in [f'W{layer}',f'b{layer}']:
            n=z[key].size
            out[key]=((u[off:off+n]*2-1)*np.float32(lim)).astype(np.float32).astype(np.float64).reshape(z[key].shape)
            off+=n
    np.savez('/work/init.npz',seed=np.array(seed),**out)
    for key in z.files:
        print(key,'init difference norm',np.linalg.norm(z[key]-out[key]),'within 1e-7 fraction',np.mean(np.abs(z[key]-out[key])<1e-7))
    print('W1 initialization cosine per row',np.sum(a*out['W1'],axis=1)/np.linalg.norm(a,axis=1)/np.linalg.norm(out['W1'],axis=1))
