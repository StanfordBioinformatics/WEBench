# WHY: Compare analytic corrections against head-weight statistics and measure surviving breed-contrast directions.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A=np.c_[W["fc1_w"],W["fc1_b"]]; B=np.c_[W["fc2_w"],W["fc2_b"]]
D=np.array([1,2,4,8,10,11]); N=np.array([0,3,6,7]); T=np.array([5,9])
keep=np.setdiff1d(np.arange(128),[123])
m=A[:,:128].mean(1)
X=np.c_[np.ones(len(keep)),m[keep]]
coef=np.linalg.lstsq(X,B[:,keep].T,rcond=None)[0].T
dmean=B[N][:,keep].mean()-B[D][:,keep].mean()
tmean=B[T][:,keep].mean()-B[N][:,keep].mean()
dslope=coef[N,1].mean()-coef[D,1].mean()
tslope=coef[T,1].mean()-coef[N,1].mean()
print("mean correction",dmean,tmean,"slope correction",dslope,tslope)
for frac in [0,0.5,1.0]:
    R=B.copy()
    ds=dmean+frac*dslope*(m-m[keep].mean())
    ts=tmean+frac*tslope*(m-m[keep].mean())
    R[D,:128]+=np.maximum(ds,0)
    R[T,:128]-=np.maximum(ts,0)
    R[D,128]+=dmean
    R[T,128]-=tmean
    R[:,123]=0
    print("\ntrend fraction",frac)
    print("row mean",R[:,:128].mean(1))
    print("row std",R[:,:128].std(1))
    print("row slope",np.linalg.lstsq(X,R[:,keep].T,rcond=None)[0][1])
    for d,t in [([1,2,11],5),([4,8,10],9)]:
        center=R[d,:128].mean(0)
        within=R[d,:128]-center
        rad=np.mean(np.sum(within**2,axis=1))
        target=R[t,:128]-center
        # For four exchangeable healthy rows, the target-minus-three-centroid
        # energy is twice the average three-source residual energy.
        print("group",d,t,"source radius",rad,"target radius",target@target,"target contrast relative size",np.sqrt((target@target)/(2*rad)))
        print("within group corr:\n",np.corrcoef(R[d+[t],:128]))
    sets=[("unaffected",[0,3,6,7]),("dogs",[1,2,11,5]),("cats",[4,8,10,9])]
    for name,inds in sets:
        C=R[inds,:128]-R[inds,:128].mean(0)
        print(name,"contrast row norms",np.linalg.norm(C,axis=1),
              "fc1 directional gains",np.linalg.norm(C@A,axis=1)/np.linalg.norm(C,axis=1))
    np.savez("/work/weight_calibration_%s.npz"%str(frac).replace(".","_"),B=R)
