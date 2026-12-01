# WHY: Diagnose low-rank changes, row redundancy, and output-relevant weight structure.
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=160)
for layer in ("conv6_w","fc1_w"):
    print("\nLAYER",layer)
    mats={s:W[s+"_"+layer].reshape(128,-1) for s in ("base","A","B")}
    for s,m in mats.items():
        sv=np.linalg.svd(m,compute_uv=False)
        rn=np.linalg.norm(m,axis=1)
        c=m@m.T/np.outer(rn,rn)
        np.fill_diagonal(c,-2)
        print(s,"singular",sv[:12],"tail",sv[-8:])
        print(s,"row norm quantiles",np.quantile(rn,[0,.1,.25,.5,.75,.9,1]))
        print(s,"nearest row cosine quantiles",np.quantile(c.max(1),[0,.25,.5,.75,1]))
    for s,t in (("A","base"),("B","base"),("A","B")):
        d=mats[s]-mats[t]
        sv=np.linalg.svd(d,compute_uv=False)
        print(s+"-"+t,"delta sing",sv[:16],"tail",sv[-5:],
              "top energies",np.cumsum(sv**2)[[0,1,3,7,15,31,63]]/np.sum(sv**2))
    if layer=="conv6_w":
        for s in ("base","A","B"):
            m=mats[s]; b=W[s+"_conv6_b"]
            print(s,"row weight sums",np.quantile(m.sum(1),[0,.1,.25,.5,.75,.9,1]))
            print(s,"bias quantiles",np.quantile(b,[0,.1,.25,.5,.75,.9,1]))
for s in ("A","B"):
    m=W[s+"_fc2_w"]; mc=m-m.mean(0,keepdims=True)
    print("\nHEAD",s, "row mean norm",np.linalg.norm(m.mean(0)), "centered norm",np.linalg.norm(mc))
    print("head column norms",np.sort(np.linalg.norm(mc,axis=0)))
    print("fc1 row sums",np.quantile(W[s+"_fc1_w"].sum(1),[0,.1,.25,.5,.75,.9,1]))
    print("fc1 col norms",np.quantile(np.linalg.norm(W[s+"_fc1_w"],axis=0),[0,.1,.25,.5,.75,.9,1]))
