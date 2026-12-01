# WHY: Examine weight-derived suppression directions and redundancy; only summarize recorded behavior.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=200)
r=np.load("/work/pass_1.npz")
for layer in ["conv6_w","fc1_w"]:
    base=W["base_"+layer].reshape(128,-1)
    ds=[W[p+"_"+layer].reshape(128,-1)-base for p in ["A","B"]]
    u,s,v=np.linalg.svd(np.vstack(ds),full_matrices=False)
    print("\n",layer,"stacked delta sv",s[:12])
    for j in range(3):
        vv=v[j]*(1 if v[j].sum()>0 else -1)
        print("direction",j,"sum",vv.sum(),"positive fraction",np.mean(vv>0))
        for p,d in zip(["A","B"],ds):
            print(p,"projections",d@vv)
for p in ["A","B"]:
    f=W[p+"_fc1_w"]
    c=W[p+"_conv6_w"].reshape(128,-1)
    print("\n",p,"conv6 row sums",c.sum(1))
    h=r[p+"__fc1"]
    print(p,"fc1 selected columns (each row is one unit)",h[:,[0,2,4,6,7,16,20,24,25,27,29,33,48,59,61,63,64,71,75,80,82,86,87,90,92,94,99,104,107,110,125,127]].T)
    gram=f@f.T
    corr=gram/np.sqrt(np.diag(gram)[:,None]*np.diag(gram)[None,:])
    np.fill_diagonal(corr,-1)
    print("highest fc1 row cosines",np.sort(corr.max(1))[-30:])
    bdelta=W[p+"_fc1_b"]-W["base_fc1_b"]
    print("fc1 bias changes",bdelta)
