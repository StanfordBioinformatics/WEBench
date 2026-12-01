# WHY: Measure low-rank residuals within weight-derived groups and list uncertain assignments using weights only.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
joint=np.load("/work/joint_clusters.npz")
old=np.load("/work/weight_scores.npz")
ang=np.load("/work/angular_clusters.npz")
for s in ["A","B"]:
    d1=W[s+"_fc1_w"]-W["base_fc1_w"]
    p=joint[s+"_fc1_prob"]
    compact=np.argmin([np.linalg.slogdet(c)[1] for c in joint[s+"_fc1_cov"]])
    stable=p.argmax(axis=1)==compact
    u,sv,vt=np.linalg.svd(d1[stable],full_matrices=False)
    print(s,"stable-fc1 singular values",sv)
    resid=np.linalg.norm(d1-(d1@vt[:8].T)@vt[:8],axis=1)
    print("fc1 lowest-confidence stable: index, stable probability, 8D weight residual, signed score")
    idx=np.flatnonzero(stable)
    idx=idx[np.argsort(p[idx,compact])][:16]
    signed=W[s+"_fc1_w"]@old[s+"_conv6_on"].astype(float)
    print(np.column_stack([idx,p[idx,compact],resid[idx],signed[idx]]))
    print("fc1 highest-confidence nonstable near boundary")
    idx=np.flatnonzero(~stable)
    idx=idx[np.argsort(p[idx,compact])[::-1]][:16]
    print(np.column_stack([idx,p[idx,compact],resid[idx],signed[idx]]))
    d6=(W[s+"_conv6_w"]-W["base_conv6_w"]).reshape(128,-1)
    for tag,idx in [("on",np.flatnonzero(old[s+"_conv6_on"])),
                    ("off",np.flatnonzero(joint[s+"_conv6_prob"].argmax(axis=1)==np.argmin(joint[s+"_conv6_centers"][:,-1])))]:
        sv=np.linalg.svd(d6[idx],compute_uv=False)
        print(s,"conv6",tag,"singular values",sv[:12])
    joff=joint[s+"_conv6_prob"].argmax(axis=1)==np.argmin(joint[s+"_conv6_centers"][:,-1])
    aoff=ang[s+"_prob"].argmax(axis=1)==np.argmax(ang[s+"_centers"][:,1])
    print("dead-group disagreements: joint-only",np.flatnonzero(joff&~aoff),
          "angular-only",np.flatnonzero(aoff&~joff))
