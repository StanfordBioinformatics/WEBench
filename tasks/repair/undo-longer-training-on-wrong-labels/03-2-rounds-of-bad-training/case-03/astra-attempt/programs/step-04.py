# WHY: Estimate affine damage signatures from output-weight quantiles, using unaffected weight rows as the reference.
import numpy as np
from scipy.stats import skew
z=np.load("/work/head_original.npz"); A,b,C,d=[z[k] for k in ("A","b","C","d")]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
lost=[0,4,5,8,9,11]; keep=[1,2,6,7]; targets=[3,10]
ps=np.array([.1,.2,.3,.4,.5,.6,.7,.8,.85,.9,.95,.975])
q=np.quantile(C,ps,axis=1).T
ref=q[keep].mean(0)
print("percentiles",ps)
print("unaffected reference",ref)
print("quantile table:\n",q)
for lo,hi in [(.1,.95),(.3,.95),(.5,.95),(.6,.95),(.5,.9)]:
    ix=(ps>=lo)&(ps<=hi)
    X=np.column_stack([ref[ix],np.ones(ix.sum())])
    print("Range",lo,hi)
    for name,rows in [("lost",lost),("targets",targets),("lostcats",[0,5,8]),("lostdogs",[4,9,11]),("cat_target",[3]),("dog_target",[10])]:
        y=q[rows].mean(0)[ix]
        slope,offset=np.linalg.lstsq(X,y,rcond=None)[0]
        print(name,"source = slope*healthy + offset:",slope,offset,"RMSE",np.sqrt(np.mean((X@[slope,offset]-y)**2)))
print("skews",skew(C,axis=1))
# Regression of incoming means onto centered label contrasts, with generic hidden-unit controls.
L=np.zeros((2,12)); L[0,[0,3,5,8]]=-1; L[0,3]=3
L[1,[4,9,10,11]]=-1; L[1,10]=3
D=L@C; D-=D.mean(1,keepdims=True)
r=A.mean(1)
controls=np.column_stack([np.ones(128),C.mean(0),C.std(0),C.max(0),np.linalg.norm(A-A.mean(1,keepdims=True),axis=1)])
for ids in [[0],[0,1],[0,1,2],[0,1,2,3],[0,1,2,3,4]]:
    X=np.column_stack([controls[:,ids],D.T])
    coef=np.linalg.lstsq(X,r,rcond=None)[0]
    print("Incoming regression controls",ids,"contrast slopes",coef[-2:],"residual std",np.std(r-X@coef))
