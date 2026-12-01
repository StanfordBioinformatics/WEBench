# WHY: Measure unit importance indicators solely from incoming/outgoing weights and changes from BASE.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
for p in ("A","B"):
    f=np.asarray(W[p+"_fc1_w"]); f0=np.asarray(W["base_fc1_w"]); d=f-f0
    o=np.asarray(W[p+"_fc2_w"]); oc=o-o.mean(0)
    c=np.asarray(W[p+"_conv6_w"]).reshape(128,-1)
    dc=c-np.asarray(W["base_conv6_w"]).reshape(128,-1)
    col=np.linalg.norm(d,axis=0)
    row=np.linalg.norm(d,axis=1)
    print("\n",p,"fc1 delta column quantiles",np.quantile(col,[0,.1,.25,.5,.75,.9,1]))
    inds=np.argsort(col)[::-1]
    print("conv6 ranked by downstream update: index update-L2 row-sum bias outgoing-L2")
    print(np.c_[inds,col[inds],c.sum(1)[inds],W[p+"_conv6_b"][inds],np.linalg.norm(f,axis=0)[inds]])
    print(p,"fc1 delta row quantiles",np.quantile(row,[0,.1,.25,.5,.75,.9,1]))
    inds=np.argsort(row)[::-1]
    print("fc1 ranked by incoming update: index update-L2 row-sum bias delta-bias output-centered-L2")
    print(np.c_[inds,row[inds],f.sum(1)[inds],W[p+"_fc1_b"][inds],
                 (W[p+"_fc1_b"]-W["base_fc1_b"])[inds],np.linalg.norm(oc,axis=0)[inds]])
    # Save rankings and score arrays so future construction uses weights only.
    np.savez("/work/"+p+"_saliency.npz",conv6_update=col,fc1_update=row,
             fc1_out=np.linalg.norm(oc,axis=0),conv6_rowsum=c.sum(1),
             fc1_rowsum=f.sum(1))
