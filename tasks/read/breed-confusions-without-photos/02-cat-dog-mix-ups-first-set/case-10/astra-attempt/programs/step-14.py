# WHY: Summarize EXECUTE measurements and compare the already-stated pair hypotheses.
# No probes, weights, or continuous score matrix are fitted to these observations.
import numpy as np
from scipy.special import softmax
np.set_printoptions(precision=3,suppress=True,linewidth=150)
batch_ids=[0,1,2,3,4,5,12,13,20]
meta=np.load("/work/probe_meta.npy")
ys=[]; ms=[]
for p,b in enumerate(batch_ids,1):
    z=np.load(f"/work/pass_{p}.npz")
    print("pass",p,"keys",z.files) if p==1 else None
    ys.append(z["source__outputs"])
    ms.append(meta[b*16:(b+1)*16])
y=np.concatenate(ys); m=np.concatenate(ms)
np.savez("/work/observations_1.npz",logits=y,meta=m)
for kind in [-1,0,1,2]:
    mask=np.ones(len(m),bool) if kind==-1 else m[:,2]==kind
    M=np.array([y[mask&(m[:,0]==j)].mean(0) for j in range(8)])
    P=np.array([softmax(y[mask&(m[:,0]==j)],axis=1).mean(0) for j in range(8)])
    print("\nkind",kind,"counts",[int(np.sum(mask&(m[:,0]==j))) for j in range(8)])
    print("mean logits:\n",M)
    print("mean softmax:\n",P)
    print("Fixed-pair contrasts: positive favors swapped, negative favors own-label.")
    for i,j in [(0,1),(2,5),(3,4),(6,7)]:
        c=(M[i,j]-M[i,i])+(M[j,i]-M[j,j])
        print((i,j),float(c))
