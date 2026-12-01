# WHY: Examine channel-wise weight shifts and already-returned activation summaries; no fitting.
import numpy as np
w=np.load("/work/source_weights.npz"); p=np.load("/work/pass_1.npz")
np.set_printoptions(precision=4,suppress=True,linewidth=200)
for s in ["A","B"]:
    d=(w[s+"_conv6_w"]-w["base_conv6_w"]).reshape(128,-1)
    u,sv,vt=np.linalg.svd(d,full_matrices=False)
    v=vt[0]*np.sign(vt[0].sum())
    c=d@v
    print(s,"conv6 top delta direction: singulars",sv[:12],
          "negative fraction",np.mean(v<0),"sum",v.sum())
    print("id  delta_projection  delta_rowsum  weight_rowsum  bias  probe_min/max_mean  spatial_active")
    for i in np.argsort(c):
        f=p[s+"__conv6"][:,i]
        print(i,*(round(float(z),4) for z in [
            c[i],d[i].sum(),w[s+"_conv6_w"][i].sum(),w[s+"_conv6_b"][i],
            f.mean((1,2)).min(),f.mean((1,2)).max(),(f>0).mean()]))
    d=w[s+"_fc1_w"]-w["base_fc1_w"]
    u,sv,vt=np.linalg.svd(d,full_matrices=False)
    v=vt[0]*np.sign(vt[0].sum()); c=d@v
    print(s,"fc1 top delta singulars",sv[:12],"top direction negative fraction",np.mean(v<0))
    print("id  delta_projection  delta_rowsum  weight_rowsum  bias  probe_min/max  positive_count")
    for i in np.argsort(c):
        f=p[s+"__fc1"][:,i]
        print(i,*(round(float(z),4) for z in [
            c[i],d[i].sum(),w[s+"_fc1_w"][i].sum(),w[s+"_fc1_b"][i],f.min(),f.max(),(f>0).sum()]))
