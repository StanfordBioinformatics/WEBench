# WHY: Measure a shared-positive receiver-weight signature as a possible
# coordinate-scaled fc1 drift direction; all fitted quantities are weight statistics.
import numpy as np
D=np.load("/work/weights.npz"); A=D["fc1_w"]; a=D["fc1_b"]; B=D["fc2_w"]
live=[1,7,6]; dead=[0,2,3,4,5,8,9,10,11]
r=A.mean(1); q=B[live].mean(0); m=B[dead].mean(0)
np.set_printoptions(precision=5,suppress=True)
vectors={
 "positive minimum":np.maximum(B[live].min(0),0),
 "positive mean minus sd":np.maximum(q-B[live].std(0),0),
 "positive mean":np.maximum(q,0),
 "receiver coherence":np.maximum(q,0)**2/np.sqrt(q*q+B[live].var(0)+1e-6),
}
for name,u in vectors.items():
    coef=np.linalg.lstsq(np.c_[np.ones(128),u],r,rcond=None)[0]
    cb=np.linalg.lstsq(np.c_[np.ones(128),u],a,rcond=None)[0]
    print(name,"count",np.count_nonzero(u),"rowmean corr",np.corrcoef(r,u)[0,1],
          "rowmean fit",coef,"bias fit",cb,"residual sd",np.std(r-coef[1]*u))
    print("edit norm",np.linalg.norm(coef[1]*u)*np.sqrt(129))
    print("corrected rowmean quantiles",np.quantile(r-coef[1]*u,[0,.1,.25,.5,.75,.9,1]))
    print("selected drift",[(j,round(coef[1]*u[j],4)) for j in [0,2,6,30,37,47,59,63,90,97,99,105,106]])
