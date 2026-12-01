# WHY: Inspect a mechanism-based inverse edit and its inter-layer geometry, without network evaluation.
import numpy as np
z=np.load("/work/source_weights.npz"); diag=np.load("/work/weight_diagnostics.npz")
A=z["fc1_w"]; B=z["fc2_w"]
delta=diag["first_layer_displacement"]; p=diag["tanh_parameters"]
Ar=A-delta[:,None]
donors=np.array([2,3,4,7,8,9]); recs=[10,11]; unaffected=[0,1,5,6]
Br=B.copy()
# A 10% donor contrast restoration, a 20% receiver-mixture inverse,
# and offsets whose receiver/donor contrast matches the weight-derived shift.
donor_offset=.020
receiver_offset=p[2]-donor_offset
for j in donors:
    Br[j]=B[j].mean()+donor_offset+1.10*(B[j]-B[j].mean())
for rec,group in [(10,[4,7,8]),(11,[2,3,9])]:
    dc=Br[group]-Br[group].mean(1,keepdims=True)
    Br[rec]=(B[rec]-B[rec].mean()-.20*dc.mean(0))/.80+B[rec].mean()-receiver_offset
np.set_printoptions(precision=5,suppress=True,linewidth=180)
for label,AA,BB in [("source",A,B),("mean-shift removed",Ar,B),("coupled inverse",Ar,Br)]:
    C=BB-BB.mean(0)
    print("\n",label)
    print("B row means",BB.mean(1))
    print("B row std",BB.std(1))
    print("B .9 quantiles",np.quantile(BB,.9,axis=1))
    print("A singular values",np.linalg.svd(AA,compute_uv=False)[:12])
    for ridge in [0,.1,.3]:
        K=np.linalg.pinv(C@C.T+ridge*np.eye(12))@C@AA
        Kc=K-K.mean(1,keepdims=True)
        print("ridge",ridge,"coefficient norms",np.linalg.norm(Kc,axis=1))
        print("coefficient means",K.mean(1))
        print("group norms unaffected/donors/receivers",
              np.mean(np.linalg.norm(Kc[unaffected],axis=1)),
              np.mean(np.linalg.norm(Kc[donors],axis=1)),
              np.mean(np.linalg.norm(Kc[recs],axis=1)))
np.savez("/work/provisional_head.npz",fc1_w=Ar,fc2_w=Br)
