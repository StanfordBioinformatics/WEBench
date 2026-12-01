# WHY: Derive pruning evidence from fine-tuning updates alone, especially outgoing-column changes.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
r=np.load("/work/pass_1.npz")
for p in ("A","B"):
    D=W[p+"_fc1_w"]-W["base_fc1_w"]
    cs=np.linalg.norm(D,axis=0)
    hs=np.linalg.norm(np.c_[D,W[p+"_fc1_b"]-W["base_fc1_b"]],axis=1)
    print("\n",p,"fc1 row delta sorted",np.sort(hs))
    print("fc1 counts > thresholds",[(t,int(np.sum(hs>t))) for t in (.35,.4,.45,.5)])
    print("conv6 column delta sorted",np.sort(cs))
    print("conv6 channel: column delta, pooled max, pooled mean")
    for i in np.argsort(cs)[::-1]:
        print(i,*np.round([cs[i],r[p+"__pooled"][:,i].max(),r[p+"__pooled"][:,i].mean()],5))
    cidx=np.argsort(cs)[-64:]
    hidx=np.argsort(hs)[-64:]
    print("top64 conv6",np.sort(cidx))
    print("top64 fc1",np.sort(hidx))
    print("excluded pooled max",np.max(r[p+"__pooled"][:,np.setdiff1d(np.arange(128),cidx)]))
    print("excluded fc1 max",np.max(r[p+"__fc1"][:,np.setdiff1d(np.arange(128),hidx)]))
