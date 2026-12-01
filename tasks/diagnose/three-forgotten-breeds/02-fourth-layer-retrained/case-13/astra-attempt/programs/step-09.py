# WHY: Check conditional weight-discrepancy alignments after isolating the strongest class direction.
import numpy as np
w=np.load("/work/source_weights.npz")
C4=np.load("/work/padding_mats.npz")["C4"]
ds=np.load("/work/class_directions.npz")
sp=np.load("/work/spatial_directions.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=200)
variants={"signed":ds["s0_d1"],"fcpositive":ds["s1_d1"],
          "channelpositive":ds["s1_d3"],"spatial":sp["t1_spTrue_bdTrue"],
          "hardspatial":sp["t100_spTrue_bdTrue"]}
for name,D in variants.items():
    G=D@D.T
    print(name,"correlations with 11",np.round(G[:,11],3))
    for mu in [.6,.7,.8]:
        q=w["conv4_b"]+mu*C4.sum(1); q-=q.mean()
        q-=D[11]*(D[11]@q)
        R=D-G[:,11,None]*D[11]
        norms=np.linalg.norm(R,axis=1)
        vals=R@q/np.maximum(norms,1e-12)
        vals[11]=np.nan
        print("mu",mu,"conditional",np.round(vals,3),"lowest",np.argsort(vals)[:5])
