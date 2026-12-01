# WHY: Inspect weight-only adaptation scores and their separations for potential structured pruning.
import numpy as np
np.set_printoptions(precision=3,linewidth=180,suppress=True)
for tag in ["A","B"]:
    d=W[tag+"_fc1_w"]-W["base_fc1_w"]
    r=d-d.mean(1,keepdims=True)
    o=W[tag+"_fc2_w"]-W[tag+"_fc2_w"].mean(0)
    dn=np.linalg.norm(d,axis=1); rn=np.linalg.norm(r,axis=1); on=np.linalg.norm(o,axis=0)
    inds=np.argsort(rn)
    print("\n",tag,"fc1 sorted by nonuniform adaptation: index, delta norm, residual norm, bias change, outgoing norm")
    print(np.c_[inds,dn[inds],rn[inds],(W[tag+"_fc1_b"]-W["base_fc1_b"])[inds],on[inds]])
    cd=W[tag+"_conv6_w"].reshape(128,-1)-W["base_conv6_w"].reshape(128,-1)
    cn=np.linalg.norm(d,axis=0)
    inds=np.argsort(cd.sum(1))[::-1]
    print(tag,"conv6 top 80 by sum-shift: index, sum shift, fc1 column delta norm")
    print(np.c_[inds[:80],cd.sum(1)[inds[:80]],cn[inds[:80]]])
