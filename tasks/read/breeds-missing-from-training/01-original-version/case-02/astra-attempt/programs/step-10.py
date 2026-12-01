# WHY: Validate the recovered initialization seed across weight tensors and test explicit RNG provenance hypotheses.
import numpy as np, time, json
from pathlib import Path
seed=int(np.load("/work/recovered_seed.npy")[0,0])
raw=np.random.RandomState(seed).randint(0,2**32,500_000,dtype=np.uint32)
u=(raw&0xffffff).astype(float)/2**24-.5
base=0; initial={}; offsets={}; report=[]
for layer in range(1,7):
    name=f"conv{layer}_w"
    w=np.asarray(W[name]);flat=w.reshape(len(w),-1)
    t=flat-flat.mean(axis=1,keepdims=True)
    t/=np.linalg.norm(t,axis=1,keepdims=True)
    small=t.ravel()[:min(t.size,4096)]
    choices=range(max(0,base-32),base+513,32)
    off=max(choices,key=lambda o:float(small@u[o:o+len(small)]))
    templ=u[off:off+w.size].reshape(w.shape)
    z=templ.reshape(len(w),-1)
    z=z-z.mean(1,keepdims=True)
    cor=(z*t).sum(1)/np.linalg.norm(z,axis=1)
    # Recover the standard un-folded initialization, not any trained head.
    init=templ*2/np.sqrt(np.prod(w.shape[1:]))
    initial[name]=init
    offsets[name]=off
    report.append((layer,off,float(np.mean(cor)),float(np.min(cor))))
    base+=w.size
print("Layer, stream offset, mean/min initialization correlation:",report)
np.savez("/work/recovered_initial_weights.npz",**initial)
Path("/work/initialization_offsets.json").write_text(json.dumps(offsets))

# Search small root seeds for common integer draws that could have supplied the torch seed.
bounds=(2**31-1,2**31,2**32-1,2**32,1_000_000_000,2**30)
targets={}
for high in bounds:
    for low in (0,1):
        span=high-low
        a=((seed-low)*2**32+span-1)//span
        b=(((seed-low+1)*2**32+span-1)//span)
        for value in range(a,b):
            if 0<=value<2**32:
                targets.setdefault(value,[]).append((low,high))
keys=np.array(sorted(targets),dtype=np.uint32)
found=[]
start=time.time()
for root in range(1_000_000):
    g=np.random.default_rng(root)
    words=g.bit_generator.random_raw(32).view(np.uint32)
    # First 64 raw 32-bit words cover several plausible ordering conventions.
    mask=np.isin(words,keys,assume_unique=False)
    for pos in np.flatnonzero(mask):
        found.append((root,int(pos),int(words[pos]),targets[int(words[pos])]))
print("Root-seed search seconds:",round(time.time()-start,2))
print("Possible root seeds / draw positions / bounds:",found)
Path("/work/root_seed_matches.json").write_text(json.dumps(found))
