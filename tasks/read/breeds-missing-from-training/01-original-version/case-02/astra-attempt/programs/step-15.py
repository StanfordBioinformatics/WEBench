# WHY: Check alternate RNG coin conventions and measure weight-only alignment of learned changes with initial head directions.
import numpy as np, json, time
from pathlib import Path
seed=int(np.load("/work/recovered_seed.npy")[0,0])
pairs=[(3,10),(4,11),(2,6),(5,8),(1,0),(12,7),(9,13)]
rootmatches=[]
for root in (3755758,4741597,279153):
    for kind in ("legacy","modern"):
        for coin in ("integer","float"):
            for sorted_pairs in (False,True):
                for low,high in ((0,2**31-1),(0,2**31),(0,2**30),(0,10**9),
                                 (1,2**31-1),(1,2**31),(1,2**30),(1,10**9)):
                    r=np.random.RandomState(root) if kind=="legacy" else np.random.default_rng(root)
                    pp=r.choice(7,4,replace=False)
                    if sorted_pairs:pp=np.sort(pp)
                    if coin=="integer":
                        bits=r.randint(2,size=4) if kind=="legacy" else r.integers(2,size=4)
                    else:
                        bits=(r.random(4)<.5).astype(int)
                    nxt=int(r.randint(low,high) if kind=="legacy" else r.integers(low,high))
                    if nxt==seed:
                        rootmatches.append((root,kind,coin,sorted_pairs,low,high,
                            sorted(pairs[int(p)][int(b)] for p,b in zip(pp,bits))))
print("Exact alternate parent-pipeline matches:",rootmatches)
Path("/work/alternate_parent_matches.json").write_text(json.dumps(rootmatches))

I=np.load("/work/recovered_initial_weights.npz")
scales={};updates={};unfolded={}
for layer in range(1,7):
    key=f"conv{layer}_w"
    w=np.asarray(W[key]);v=I[key]
    wc=w-w.mean(axis=(2,3),keepdims=True)
    vc=v-v.mean(axis=(2,3),keepdims=True)
    a=(wc*vc).sum(axis=(1,2,3))/(vc*vc).sum(axis=(1,2,3))
    scales[layer]=a
    unfolded[layer]=w/a[:,None,None,None]
    updates[layer]=unfolded[layer]-v
    print("Layer",layer,"scale range",np.round([a.min(),np.median(a),a.max()],3),
          "relative change",round(float(np.linalg.norm(updates[layer])/np.linalg.norm(v)),3))
np.savez("/work/initialization_subtracted.npz",
         **{f"update{i}":updates[i] for i in updates},
         **{f"scale{i}":scales[i] for i in scales})

def collapsed(arrays):
    c={i:arrays[i].sum(axis=(2,3)) for i in range(2,7)}
    c4=np.zeros((96,96))
    for g in range(4):c4[g*24:(g+1)*24,g*24:(g+1)*24]=c[4][g*24:(g+1)*24]
    return c[6]@c[5]@(np.eye(96)+.5*c4)@c[3]@c[2]
paths=[collapsed({i:I[f"conv{i}_w"] for i in range(1,7)}),collapsed(unfolded)]
raw=np.random.RandomState(seed).randint(0,2**32,345000,dtype=np.uint32)
u=(raw&0xffffff).astype(float)/2**24-.5
def head(off):
    fc1=u[off:off+16384].reshape(128,128)
    fc2=u[off+16512:off+16512+1280].reshape(10,128)
    f=fc2@fc1
    return f-f.mean(axis=0,keepdims=True)
def frac(direction,delta):
    q,sv,_=np.linalg.svd(direction.T,full_matrices=False)
    q=q[:,:9]
    return float(np.linalg.norm(q.T@delta)**2/np.linalg.norm(delta)**2)
rng=np.random.default_rng(943)
heads=[head(309440+off) for off in (0,128,256)]
heads += [(lambda a:a-a.mean(0,keepdims=True))(
    rng.uniform(-.5,.5,(10,128))@rng.uniform(-.5,.5,(128,128))) for _ in range(200)]
for layer in (1,6):
    for power in (0,1):
        d=updates[layer]/scales[layer][:,None,None,None]**power
        d=d.reshape(len(d),-1)
        for pidx,path in enumerate(paths if layer==1 else [None]):
            scores=np.array([frac(f@path if path is not None else f,d) for f in heads])
            print("Alignment: layer",layer,"scale power",power,"path",pidx,
                  "candidate fractions",np.round(scores[:3],4),
                  "null mean/std",np.round([scores[3:].mean(),scores[3:].std()],4),
                  "candidate null percentiles",[float(np.mean(scores[3:]<=x)) for x in scores[:3]])
