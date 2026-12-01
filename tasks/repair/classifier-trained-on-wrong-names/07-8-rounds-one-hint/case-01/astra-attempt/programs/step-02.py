# WHY: Compare head tensors and label-group geometry using weights only.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=160)
A=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"])
B=np.asarray(W["fc2_w"]); d=np.asarray(W["fc2_b"])
groups=[[0,5,7,10],[2,6,11,1],[4,8,9,3]]
targets=[10,1,3]
sources=[0,2,4,5,6,7,8,9,11]
Ac=A-A.mean(1,keepdims=True)
Bc=B-B.mean(1,keepdims=True)
print("Centered fc2 Gram:\n",Bc@Bc.T)
print("Centered fc2 correlations:\n",(Bc@Bc.T)/np.outer(np.linalg.norm(Bc,axis=1),np.linalg.norm(Bc,axis=1)))
m=A.mean(1)
features={
"bias":b,
"incoming norm":np.linalg.norm(Ac,axis=1),
"outgoing mean":B.mean(0),
"target mean":B[targets].mean(0),
"source mean":B[sources].mean(0),
"target-source":B[targets].mean(0)-B[sources].mean(0),
"outgoing norm":np.linalg.norm(Bc,axis=0),
}
for n,v in features.items():
    print(n,"mean",np.mean(v),"sd",np.std(v),"corr with fc1 mean",np.corrcoef(m,v)[0,1])
X=np.column_stack([np.ones(128),B.T])
coef=np.linalg.lstsq(X,m,rcond=None)[0]
res=m-X@coef
print("fc1 row means regression onto output rows: coefficients",coef)
print("row means residual sd",res.std(),"original sd",m.std())
print("fc1 mean distribution",np.quantile(m,[0,.05,.1,.25,.5,.75,.9,.95,1]))
print("fc1 bias distribution",np.quantile(b,[0,.05,.1,.25,.5,.75,.9,.95,1]))
print("fc1 mean vs bias regression",np.polyfit(m,b,1))
print("fc2 per row: index, mean, bias, centered norm, positive share, centered skew")
for i in range(12):
    z=Bc[i]/Bc[i].std()
    print(i,B[i].mean(),d[i],np.linalg.norm(Bc[i]),(B[i]>0).mean(),np.mean(z**3))
for name in ["conv6_w","conv6_b","conv5_w","conv5_b"]:
    a=np.asarray(W[name])
    print(name,"mean",a.mean(),"sd",a.std(),"range",a.min(),a.max())
print("conv6 bias:\n",W["conv6_b"])
