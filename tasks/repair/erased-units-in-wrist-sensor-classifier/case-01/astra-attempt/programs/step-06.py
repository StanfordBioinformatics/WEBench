# WHY: Compare stored weights with default-initialization arithmetic; this uses no inputs or activations.
import numpy as np, time
C=W["W3"]; offset=320*96+320+16*320+16
target=C[:,[2,4]].ravel()
best=[]
seeds=list(range(10000))+[12345,20240,20250,31415,54321,123456,20240101,20250101,20250308]
t=time.time()
for seed in seeds:
    r=np.random.RandomState(seed).randint(0,2**32,size=offset+5120,dtype=np.uint32)
    a=((r[offset:].reshape(320,16)[:,[2,4]].ravel() & np.uint32(2**24-1)).astype(float)/2**24-.5)*.5
    mse=np.mean((a-target)**2)
    if len(best)<5 or mse<best[-1][0]:
        best.append((mse,seed,float(np.corrcoef(a,target)[0,1])))
        best=sorted(best)[:5]
    if mse<0.002:
        print("strong match",mse,seed,"correlation",np.corrcoef(a,target)[0,1])
        break
print("best",best,"seconds",time.time()-t)
seed=best[0][1]
r=np.random.RandomState(seed).randint(0,2**32,size=54456,dtype=np.uint32)
u=(r&np.uint32(2**24-1)).astype(np.float64)/2**24
pos=0;init={}
for name in ["W1","b1","W2","b2","W3","b3","W4","b4"]:
    shape=W[name].shape; n=int(np.prod(shape))
    fan={"W1":96,"b1":96,"W2":320,"b2":320,"W3":16,"b3":16,"W4":320,"b4":320}[name]
    bound=np.float32(1/np.sqrt(fan))
    # Float32 endpoints; the double computation approximates the fused multiply-add used by uniform_.
    init[name]=((u[pos:pos+n]*float(np.float32(2*bound))-float(bound)).astype(np.float32)).reshape(shape).astype(float)
    pos+=n
np.savez("/work/init_guess.npz",seed=np.array(seed),**init)
for name in init:
    mask=np.ones(W[name].shape,dtype=bool)
    if name in ["W2","b2"]:mask[W["lost_units"].astype(int)]=False
    a=W[name][mask];b=init[name][mask]
    print(name,"corr",np.corrcoef(a,b)[0,1],"delta rms",np.sqrt(np.mean((a-b)**2)),"exact",np.mean(a==b))
