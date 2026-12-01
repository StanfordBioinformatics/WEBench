# WHY: Search untouched weight fingerprints at arbitrary offsets and compute weight-only cross-layer relationships.
import numpy as np,time
z=np.load('/work/source.npz')
np.set_printoptions(precision=4,suppress=True,linewidth=180)
lim=np.float32(1/np.sqrt(12))
q=np.rint((z['W2'][217]/float(lim)+1)*2**23).astype(np.uint32)
print('W2 row217 low24 candidate',q)
recon=((q.astype(float)/2**23-1)*lim).astype(np.float32).astype(float)
print('Fingerprint reconstruction error',np.max(np.abs(recon-z['W2'][217])))
t=time.time();found=None
target=np.rint((z['W3'][186,:4]+.0625)*2**27).astype(np.uint32)
for seed in range(10000):
    raw=np.random.RandomState(seed).randint(0,2**32,size=200000,dtype=np.uint32)
    inds=np.flatnonzero((raw&0xffffff)==q[0])
    for i in inds:
        if i+12<=len(raw) and np.all((raw[i:i+12]&0xffffff)==q):
            found=(seed,int(i)-1164-217*12)
            break
    if found is not None:break
print('Arbitrary-offset fingerprint match',found,'seconds',time.time()-t)
if found is not None:
    np.save('/work/seed_shift.npy',np.array(found,dtype=np.int64))
    seed,shift=found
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
    print('W1 initial cosine',np.sum(z['W1']*out['W1'],axis=1)/np.linalg.norm(z['W1'],axis=1)/np.linalg.norm(out['W1'],axis=1))
A=z['W1'];B=z['W2']
T=z['W4']@z['W3']@B
def corr(a):
    return a.T@a/np.outer(np.linalg.norm(a,axis=0),np.linalg.norm(a,axis=0))
print('Linear class-template cosine',corr(T))
G1=corr(A.T)
for tag,X in [('W2',B),('W3W2',z['W3']@B),('templates',T)]:
    G=corr(X)
    print(tag,'per-row offdiagonal correlation with W1',
          [np.corrcoef(np.delete(G1[j],j),np.delete(G[j],j))[0,1] for j in range(12)])
