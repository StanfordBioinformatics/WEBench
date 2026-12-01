# WHY: Inspect bias/update relationships and weight-derived directions for an algebraic partition.
import numpy as np
d=np.load("/work/weight_diagnostics.npz")
cl=np.load("/work/update_clusters.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=170)
for p in ["A","B"]:
    coeff=d[p+"_coeff"]
    L=np.where(coeff<-.85)[0]
    rest=np.setdiff1d(np.arange(128),L)
    down=np.linalg.norm(W[p+"_fc1_w"]-W["base_fc1_w"],axis=0)
    N=rest[np.argsort(down[rest])[-32:]]
    D=np.setdiff1d(rest,N)
    print("\n",p,"tentative L/N/D",len(L),len(N),len(D))
    for name,ix in [("L",L),("N",N),("D",D)]:
        print(name,"indices",np.sort(ix))
        print(name,"conv6 bias quantiles",np.quantile(W[p+"_conv6_b"][ix],[0,.25,.5,.75,1]))
    # Project fc1 rows onto the indicator of the strongly shifted conv6 group.
    # This is a direction derived solely from the weight partition.
    v=np.zeros(128);v[L]=1
    t=W[p+"_fc1_w"]@v
    print("fc1 projection onto L indicator, sorted",np.sort(t))
    print("fc1 negative projection units",np.where(t<0)[0])
    print("fc1 projection by index",t)
    print("coeff versus conv6 bias correlation",np.corrcoef(coeff,W[p+"_conv6_b"])[0,1])
