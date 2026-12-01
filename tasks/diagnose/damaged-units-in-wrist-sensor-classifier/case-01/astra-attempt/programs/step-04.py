# WHY: Broaden the weight-fingerprint search and locate other untouched columns, using no inputs or activations.
import numpy as np,time
z=np.load('/work/source.npz')
a=z['W3']
cols=np.flatnonzero((np.max(np.abs(a),axis=0)<=.0625)&np.all(a*2**27==np.round(a*2**27),axis=0))
print('Exact initialization-grid W3 columns:',cols)
print('Best grid fractions by column',sorted(enumerate(np.mean(a*2**27==np.round(a*2**27),axis=0)),key=lambda p:-p[1])[:20])
target=np.rint((a[186,:4]+.0625)*2**27).astype(np.uint32)
offset=52108
t=time.time(); found=None
# First test common larger seeds, then a moderate exhaustive range.
seeds=[12345,123456,1234567,2024,2025,2026,31415,314159,271828,8675309,42,1337,1729]
seeds+=list(range(10000,200000))
for seed in seeds:
    raw=np.random.RandomState(seed).randint(0,2**32,size=offset+4,dtype=np.uint32)
    if np.all((raw[-4:]&0xffffff)==target):
        found=(seed,0); break
print('Fixed-offset result',found,'seconds',time.time()-t)
if found is None:
    for seed in range(1000):
        raw=np.random.RandomState(seed).randint(0,2**32,size=300000,dtype=np.uint32)
        inds=np.flatnonzero((raw&0xffffff)==target[0])
        for i in inds:
            if i+4<=len(raw) and np.all((raw[i:i+4]&0xffffff)==target):
                found=(seed,int(i)-offset);break
        if found is not None:break
print('Final result',found,'seconds',time.time()-t)
if found is not None:
    seed,shift=found
    np.save('/work/seed_shift.npy',np.array(found,dtype=np.int64))
    raw=np.random.RandomState(seed).randint(0,2**32,size=80564+max(shift,0),dtype=np.uint32)
    u=(raw&0xffffff).astype(np.float64)/2**24
    out={};off=shift
    for layer in range(1,5):
        lim=np.float32(1/np.sqrt(z[f'W{layer}'].shape[1]))
        for key in [f'W{layer}',f'b{layer}']:
            n=z[key].size
            out[key]=((u[off:off+n]*2-1)*lim).astype(np.float32).astype(np.float64).reshape(z[key].shape)
            off+=n
    np.savez('/work/init.npz',**out)
    for key in z.files:
        print(key,'difference norm',np.linalg.norm(z[key]-out[key]),'within 1e-7 fraction',np.mean(np.abs(z[key]-out[key])<1e-7))
    print('W1 row initial cosine',np.sum(z['W1']*out['W1'],axis=1)/np.linalg.norm(z['W1'],axis=1)/np.linalg.norm(out['W1'],axis=1))
