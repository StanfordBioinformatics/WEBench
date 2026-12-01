# WHY: Decompose weight-template alignments by edit support; this does not use network behavior.
import numpy as np
F=np.asarray(W["fc2_w"]); cs=[3,8,14,10,12,6,11,5,9,2]
T=np.load("/work/weight_moment_templates.npz")
keys=["identity_0.4_0.3_5","identity_0.4_0.3_15",
      "conv6_local_0.4_0.3_5","conv6_local_0.4_0.3_15"]
low=np.zeros(128,bool); low[[24,44,88,110,115]]=True
for key in keys:
    M=T[key]
    print("\nMODEL",key)
    for j,c in enumerate(cs):
        E=np.asarray(W[f"edit{j}_dw"])
        changed=np.flatnonzero(np.linalg.norm(E,axis=1))
        rs=[r for r in changed if r!=c]
        big=np.max(np.abs(E),axis=0)>.004
        if rs:
            bait=big & (np.abs(E[c]+E[rs[0]])<1e-8)
        else:
            bait=big & (F[c]>.055) & ~low
        core=big & ~bait & ~low
        fog=~(bait|core|low)
        print("edit",j,"[bait, core, low-row-sum, fog]")
        for r in changed:
            print(" row",r,np.round([E[r,mask]@M[c,mask] for mask in [bait,core,low,fog]],4))
        if j in [2,5,8]:
            print(" named/rival classifier weight cosine:",
                  np.dot(F[c],F[rs[0]])/(np.linalg.norm(F[c])*np.linalg.norm(F[rs[0]])))
