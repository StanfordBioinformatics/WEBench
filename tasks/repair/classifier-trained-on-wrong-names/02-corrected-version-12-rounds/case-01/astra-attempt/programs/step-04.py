# WHY: Examine incoming/outgoing weight statistics of possible common-mode units, without evaluating the network.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A=np.asarray(W["fc1_w"]); ab=np.asarray(W["fc1_b"])
B=np.asarray(W["fc2_w"]); bb=np.asarray(W["fc2_b"])
D=[0,1,2,4,5,6,9,10,11]; T=[3,7,8]
rm=A.mean(1); tm=B[T].mean(0); ts=B[T].std(0); dm=B[D].mean(0); ds=B[D].std(0)
print("unit, incoming sum/std/bias, recipient mean/std, donor mean/std")
for i in np.argsort(rm)[::-1]:
    print(f"{i:3d}",np.round([128*rm[i],A[i].std(),ab[i],tm[i],ts[i],dm[i],ds[i]],4))
print("weight-only category means")
for lo,hi in [(-10,-2),(-2,0),(0,2),(2,4),(4,10)]:
    ids=np.where((128*rm>=lo)&(128*rm<hi))[0]
    print(lo,hi,len(ids),"bias",ab[ids].mean(),"Btarget",tm[ids].mean(),"target std",ts[ids].mean(),"donor mean",dm[ids].mean(),"donor std",ds[ids].mean())
# Correlations between row-sum direction and normalized layer-weight directions.
for name,v in [("target mean",tm),("target-positive mean",np.maximum(tm,0)),
               ("donor-target difference",tm-dm),("constant",np.ones(128)),
               ("target mean / target rms", tm/np.sqrt((B[T]**2).mean(0)+1e-12))]:
    print(name,"direction norm",np.linalg.norm(v),"A alignment",np.linalg.norm(v@A)/np.linalg.norm(v),
          "A projection mean",np.mean(v@A)/np.linalg.norm(v),
          "A projection column relative std",np.std(v@A)/(abs(np.mean(v@A))+1e-12))
print("incoming bias vs rowmean slope",np.polyfit(rm,ab,1))
