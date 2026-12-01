# WHY: Quantify peer-row suppression with weight-only spectral residuals, and summarize the completed non-adaptive EXECUTE probes.
import numpy as np
D=np.load("/work/head.npz"); F=D["F"]; H=D["H"]
U,s,_=np.linalg.svd(H,full_matrices=False)
A=[0,5,7,10]; Bpeer=[1,2,11]; Cpeer=[3,4,9]
np.set_printoptions(precision=6,suppress=True,linewidth=170)
for k in [4,6,8,9,10,12,16]:
    q=np.ones(128)-U[:,:k]@U[:,:k].sum(axis=0)
    R=F-(F@U[:,:k])@U[:,:k].T
    offset=F@q/q.sum()
    noise=np.std(R-offset[:,None]*q[None,:],axis=1,ddof=1)
    print("rank",k,"offsets",offset)
    print("  A baseline",offset[A].mean(),
          "B peers",offset[Bpeer].mean(),"C peers",offset[Cpeer].mean(),
          "B-A",offset[Bpeer].mean()-offset[A].mean(),
          "C-A",offset[Cpeer].mean()-offset[A].mean())
    print("  residual scales",noise)
k=9
q=np.ones(128)-U[:,:k]@U[:,:k].sum(axis=0)
R=F-(F@U[:,:k])@U[:,:k].T
offset=F@q/q.sum()
rng=np.random.default_rng(719)
contrasts=np.stack([R[Bpeer].mean(axis=0)-R[A].mean(axis=0),
                    R[Cpeer].mean(axis=0)-R[A].mean(axis=0),
                    R[Bpeer].mean(axis=0)-R[Cpeer].mean(axis=0)])
ix=rng.integers(0,128,size=(20000,128))
boot=contrasts[:,ix].mean(axis=2)*(128/q.sum())
print("Descriptive column-bootstrap 95% intervals: B-A, C-A, B-C")
print(np.quantile(boot,[.025,.5,.975],axis=1).T)
O=np.concatenate([np.load(f"/work/pass_{p}.npz")["source__outputs"] for p in range(1,9)])
for name,ixs in [("textures",slice(0,64)),("drawings",slice(64,128))]:
    Z=O[ixs]
    print(name)
    for g in [A,[1,2,8,11],[3,4,6,9]]:
        wins=np.asarray(g)[Z[:,g].argmax(axis=1)]
        print("  group",g,"winner counts",[(c,int(np.sum(wins==c))) for c in g])
np.savez("/work/diagnostic_summary.npz",offsets=offset,contrasts=contrasts,logits=O)
