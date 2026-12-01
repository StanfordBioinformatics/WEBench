# WHY: Define weight-only conv6 masks and analyze fc1 geometry for algebraic compression.
import numpy as np
w=np.load("/work/source_weights.npz"); c=np.load("/work/weight_clusters.npz")
p=np.load("/work/pass_1.npz")
np.set_printoptions(precision=4,suppress=True,linewidth=180)
save={}
for s in ["A","B"]:
    d6=np.column_stack([(w[s+"_conv6_w"]-w["base_conv6_w"]).reshape(128,-1),
                       w[s+"_conv6_b"]-w["base_conv6_b"]])
    centers=c[s+"_conv6_unit_centers"]
    suppress=np.argmin(centers.sum(1))
    v=centers[suppress]/np.linalg.norm(centers[suppress])
    suppression=d6@v/np.linalg.norm(d6,axis=1)
    keep=np.sort(np.argsort(suppression)[:64])
    drop=np.setdiff1d(np.arange(128),keep)
    # The large, mixed-sign update cluster defines a weight-derived carrier direction.
    raw=c[s+"_conv6_raw_centers"]; labels=c[s+"_conv6_raw_labels"]
    mixed=np.argmax(np.linalg.norm(raw,axis=1)*(raw.sum(1)<0))
    carrier=(labels==mixed).astype(float)
    F=w[s+"_fc1_w"]
    margin=(F@carrier+w[s+"_fc1_b"])/np.linalg.norm(F[:,keep],axis=1)
    d1=w[s+"_fc1_w"]-w["base_fc1_w"]
    D=np.column_stack([d1,w[s+"_fc1_b"]-w["base_fc1_b"]])
    print("\n",s,"KEEP conv6",keep)
    print("DROP conv6",drop)
    print("suppression cosine: kept range",suppression[keep].min(),suppression[keep].max(),
          "dropped range",suppression[drop].min(),suppression[drop].max())
    print("Diagnostic dropped pooled max",p[s+"__pooled"][:,drop].max(),
          "dropped pooled total per probe",p[s+"__pooled"][:,drop].sum(1))
    print("carrier channels",np.where(carrier)[0])
    ids=np.argsort(np.linalg.norm(D,axis=1))[:72]
    _,sv,vt=np.linalg.svd(D[ids],full_matrices=False)
    print("small-change 72 spectrum",sv[:12])
    residual=np.linalg.norm(D-(D@vt[:2].T)@vt[:2],axis=1)
    print("fc1 id | margin | delta norm | delta pos fraction | rank2 residual | probe min/max")
    for i in np.argsort(residual):
        print(i,round(margin[i],3),round(np.linalg.norm(D[i]),3),
              round(np.mean(d1[i]>0),3),round(residual[i],3),
              round(float(p[s+"__fc1"][:,i].min()),3),round(float(p[s+"__fc1"][:,i].max()),3))
    save[s+"_conv6_keep"]=keep
    save[s+"_conv6_suppression"]=suppression
    save[s+"_carrier"]=carrier
    save[s+"_fc1_margin"]=margin
    save[s+"_fc1_delta_residual"]=residual
np.savez("/work/geometry.npz",**save)
