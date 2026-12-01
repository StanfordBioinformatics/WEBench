# WHY: Estimate a shared, nonnegative Adam suppression shift from weight residuals and quantify its uncertainty.
import numpy as np
D=np.load("/work/head_original.npz"); A=D["A"]; B=D["B"]; Q=B[:,:128]
G=np.load("/work/weight_geometry.npz"); u=G["u"]; R=G["R"]
np.set_printoptions(precision=6,suppress=True,linewidth=180)
un=np.array([0,3,6,7]); lost=np.array([1,2,4,8,10,11]); target=np.array([5,9])
for k in [6,8,10,12]:
    X=np.c_[np.ones(128),u[:,:k]]
    coef=np.linalg.lstsq(X,Q.T,rcond=None)[0]
    mu=coef[0]
    base=mu[un].mean()
    d=base-mu[lost].mean()
    t=mu[target].mean()-base
    loading=np.zeros(12);loading[lost]=-1;loading[target]=t/d
    lc=loading-loading.mean()
    residual=Q-(X@coef).T
    shape=lc@residual/(lc@lc)
    # Within-status row differences cancel the putative common damage factor.
    centered=[]
    for ids in [un,lost,target]:
        centered.extend(residual[ids]-residual[ids].mean(0))
    centered=np.array(centered)
    noise=np.sum(centered**2)/((12-3)*(128-k-1))
    obsvar=np.mean(shape**2)
    noisevar=noise/(lc@lc)
    shrink=max(0,1-noisevar/obsvar)
    vec=d+shrink*shape
    print("k",k,"donor shift",d,"target shift",t,"loading target",t/d)
    print("shape std",shape.std(),"noise std",noisevar**.5,"shrink",shrink,"shift quantiles",np.quantile(vec,[0,.1,.5,.9,1]))
    print("shift corr with fc1 mean/norm/bias",
          np.corrcoef(np.c_[vec,A[:,:128].mean(1),np.linalg.norm(A[:,:128],axis=1),A[:,-1]].T)[0,1:])
    if k==8:
        np.savez("/work/output_shift_estimate.npz",mu=mu,d=d,t=t,loading=loading,shape=shape,noise=noise,shrink=shrink,vec=vec)
