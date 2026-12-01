# WHY: Analyze ranks, channel similarities, and change distributions; no network evaluation.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
for name in ["conv5_w","conv6_w","fc1_w","fc2_w"]:
    for s in ["base","A","B"]:
        key=s+"_"+name
        if key not in W: continue
        m=np.asarray(W[key]).reshape(W[key].shape[0],-1)
        sv=np.linalg.svd(m,compute_uv=False)
        norm=np.linalg.norm(m,axis=1)
        cos=(m@m.T)/(norm[:,None]*norm[None,:])
        np.fill_diagonal(cos,-2)
        print(key,"row norms quantiles",np.quantile(norm,[0,.1,.25,.5,.75,.9,1]))
        print("  singulars",sv)
        print("  max other cosine quantiles",np.quantile(cos.max(axis=1),[0,.25,.5,.75,.9,1]))
for name in ["conv6_w","fc1_w"]:
    print("\nCHANGES",name)
    for s,t in [("A","base"),("B","base"),("A","B")]:
        a=np.asarray(W[s+"_"+name]).reshape(128,-1); b=np.asarray(W[t+"_"+name]).reshape(128,-1)
        d=a-b
        print(s,t,"delta row norm",np.quantile(np.linalg.norm(d,axis=1),[0,.1,.25,.5,.75,.9,1]))
        print("  cos rows",np.quantile(np.sum(a*b,axis=1)/(np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)),[0,.1,.25,.5,.75,.9,1]))
        print("  delta singulars",np.linalg.svd(d,compute_uv=False))
