# WHY: Measure weight-only associations between label-collapse directions and first-layer offsets.
import numpy as np
D=np.load("/work/head_original.npz"); A=D["A"]; B=D["B"]; F=A[:,:128]; Q=B[:,:128]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
C=np.eye(12)-np.ones((12,12))/12
Qc=C@Q
R=np.zeros((2,12))
R[0,[1,2,11]]=1/3; R[0,5]=-1
R[1,[4,8,10]]=1/3; R[1,9]=-1
Z=(R@Q).T
print("two collapse directions corr:\n",np.corrcoef(Z.T))
print("corr with first-layer mean, bias, norm:\n",np.corrcoef(np.c_[Z,F.mean(1),A[:,-1],np.linalg.norm(F,axis=1)].T))
for name,y in [("meanA",F.mean(1)),("biasA",A[:,-1])]:
    X=np.c_[np.ones(128),Z]
    coef=np.linalg.lstsq(X,y,rcond=None)[0]
    print(name,"coef on [constant, dog collapse, cat collapse]",coef,
          "residstd",np.std(y-X@coef),"ystd",y.std())
    X=np.c_[np.ones(128),Qc.T]
    coef=np.linalg.lstsq(X,y,rcond=None)[0]
    print(name,"all class coef",coef, "residstd",np.std(y-X@coef))
print("centered B x meanA",Qc@F.mean(1))
print("centered B x biasA",Qc@A[:,-1])
print("B x meanA",Q@F.mean(1))
print("label contrasts B Gram\n",Qc@Qc.T)
print("linear weight-product class norms", np.linalg.norm(Qc@F,axis=1))
print("linear weight-product class row sums", (Qc@F).sum(1))
print("fc1 column mean corr with conv6 bias",np.corrcoef(F.mean(0),W["conv6_b"])[0,1])
print("fc1 colnorm corr with conv6 bias",np.corrcoef(np.linalg.norm(F,axis=0),W["conv6_b"])[0,1])
print("conv6 bias quantiles",np.quantile(W["conv6_b"],[0,.1,.25,.5,.75,.9,1]))
print("meanA std across class-aligned projections",
      np.linalg.norm(np.linalg.lstsq(np.c_[np.ones(128),Z],F,rcond=None)[0],axis=1))
