# WHY: Inspect outgoing update norms and singular-direction coordinates as weight-only evidence of channel suppression.
import numpy as np
Z=np.load("/work/source_weights.npz")
P=np.load("/work/pass_1.npz")
np.set_printoptions(precision=4,suppress=True,linewidth=180)
for p in ["A","B"]:
    d1=Z[p+"_fc1_w"]-Z["base_fc1_w"]
    col=np.linalg.norm(d1,axis=0)
    d6=(Z[p+"_conv6_w"]-Z["base_conv6_w"]).reshape(128,-1)
    u,s,v=np.linalg.svd(d6,full_matrices=False)
    if v[0].sum()<0: u[:,0]*=-1; v[0]*=-1
    print("\n",p,"sorted fc1 column-update norms",np.sort(col))
    print("indices with smallest 64 column updates",np.argsort(col)[:64])
    # Measurements are printed for diagnosis only, not used to construct weights.
    g=P[p+"__pooled"].mean(0)
    tab=np.stack([np.arange(128),col,u[:,0]*s[0],g],axis=1)
    print("index / outgoing update / first delta-SVD coordinate / measured pooled mean")
    print(tab[np.argsort(col)])
    c2=Z[p+"_fc2_w"]; c2=c2-c2.mean(axis=0)
    print("centered fc2 col norms sorted",np.sort(np.linalg.norm(c2,axis=0)))
