# WHY: Check plausible alternative initialization layouts and draw offsets against unchanged W2.
import numpy as np, heapq, time
a=np.load('/work/source_weights.npz')
targets=np.stack([a['W2'].ravel(),a['W2'].T.ravel()])
targets-=targets.mean(1,keepdims=True)
targets/=np.linalg.norm(targets,axis=1,keepdims=True)
offsets=[0,9408,9420,20322]
t=time.time(); heap=[]; hit=None
for seed in range(1000000):
    z=np.random.RandomState(seed).randint(0,2**32,size=21090,dtype=np.uint32)
    v=np.stack([(z[o:o+768]&0xffffff).astype(float)/2**24*2-1 for o in offsets])
    v/=np.linalg.norm(v,axis=1,keepdims=True)
    scores=v@targets.T
    p=int(np.argmax(scores)); i,k=np.unravel_index(p,scores.shape)
    score=float(scores[i,k])
    item=(score,seed,offsets[i],k)
    if len(heap)<10: heapq.heappush(heap,item)
    elif score>heap[0][0]: heapq.heapreplace(heap,item)
    if score>.4:
        hit=item; print('strong match',hit,flush=True); break
print('elapsed',time.time()-t,'last seed',seed,'best',sorted(heap,reverse=True))
np.save('/work/rng_alternative_search.npy',np.array(sorted(heap,reverse=True)))
