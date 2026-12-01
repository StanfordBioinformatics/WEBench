# WHY: Test corner-weight initialization fingerprints with unknown RNG offsets, comparing only weight differences.
import numpy as np, time
z=np.load("/work/source.npz"); a=z["W1"]
corn=np.array([0,1,26,27])
tar=a[:,corn]-a[:,corn].mean(1,keepdims=True)
N=130000
best=[]; motif=[]
t=time.time()
for seed in range(2000):
    r=np.random.RandomState(seed).randint(0,2**32,size=N+12*784+28,dtype=np.uint32)
    f=((r&0xffffff).astype(np.float64)/2**24*2-1)/28
    # Test three distinct reference rows; at least one must be uncorrupted unless all three are faulty.
    for row in [0,2,7]:
        lo=row*784
        q=np.stack([f[lo+k:lo+k+N] for k in corn],axis=1)
        q-=q.mean(1,keepdims=True)
        errs=np.mean((q-tar[row])**2,axis=1)
        inds=np.argpartition(errs,2)[:2]
        for off in inds:
            src=f[off:off+12*784].reshape(12,784)[:,corn]
            src-=src.mean(1,keepdims=True)
            ee=np.sqrt(np.mean((src-tar)**2,axis=1))
            score=np.sort(ee)[8]
            if len(best)<10 or score<best[-1][0]:
                best.append((score,seed,int(off),row,ee))
                best.sort(key=lambda x:x[0]);best=best[:10]
            mm=float(np.sqrt(errs[off]))
            if len(motif)<5 or mm<motif[-1][0]:
                motif.append((mm,seed,int(off),row))
                motif.sort();motif=motif[:5]
print("seconds",time.time()-t)
np.set_printoptions(precision=7,suppress=True)
for item in best: print(item)
print("closest individual motifs",motif)
