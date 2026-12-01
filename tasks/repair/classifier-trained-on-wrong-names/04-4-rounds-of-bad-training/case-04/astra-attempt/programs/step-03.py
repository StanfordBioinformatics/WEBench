# WHY: Analyze centered weight geometry and candidate drift directions; all quantities are weight-derived.
import numpy as np
w=np.load("/work/supplied.npz"); A=w["fc1_w"]; b=w["fc1_b"]; B=w["fc2_w"]; c=w["fc2_b"]
groups=[[0,3,7,8],[4,6,9,10],[1,2,5,11]]; ts=[3,4,5]; ks=[0,1,2,6,7,8,9,10,11]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
Br=B-B.mean(1,keepdims=True)
Bc=Br-Br.mean(0,keepdims=True)
print("double-centered B row norms",np.linalg.norm(Bc,axis=1))
print("double-centered B correlation\n",np.corrcoef(Bc))
print("double-centered group contrasts:")
for g,t in zip(groups,ts):
    k=[i for i in g if i!=t]
    print(g, "target donor dots",Bc[t]@Bc[k].T, "donor Gram",Bc[k]@Bc[k].T)
d=B[ts].mean(0)-B[ks].mean(0); dc=d-d.mean()
y=A.mean(1)
print("Amean standard deviation",y.std(),"d standard deviation",d.std())
X=np.column_stack([np.ones(128),dc])
beta=np.linalg.lstsq(X,y,rcond=None)[0]
print("linear drift coefficients",beta, "residual std",(y-X@beta).std())
inds=np.argsort(d)
print("d bins: dmean, Amean, residualstd, Bkmean, Btmean, fc1bias")
for ii in np.array_split(inds,8):
    print(np.array([d[ii].mean(),y[ii].mean(),(y-X@beta)[ii].std(),B[ks][:,ii].mean(),B[ts][:,ii].mean(),b[ii].mean()]))
D=np.array([B[t]-B[[i for i in g if i!=t]].mean(0) for g,t in zip(groups,ts)]).T
D-=D.mean(0)
print("three contrasts regression",np.linalg.lstsq(np.column_stack([np.ones(128),D]),y,rcond=None)[0])
print("Amean vs B class full regression",np.linalg.lstsq(np.column_stack([np.ones(128),Bc.T]),y,rcond=None)[0])
print("Amean std after output regression",np.std(y-np.column_stack([np.ones(128),Bc.T])@np.linalg.lstsq(np.column_stack([np.ones(128),Bc.T]),y,rcond=None)[0]))
Ac=A-y[:,None]
print("B Ac class product norms",np.linalg.norm(Bc@Ac,axis=1))
print("B Ac product cosine\n",np.corrcoef(Bc@Ac))
print("fc1 column correlations of Amean and dc")
p=dc@A/(dc@dc)
print("projection onto d coefficient by input column",p)
print("coefficient mean/std",p.mean(),p.std())
print("fc1 bias regression on d",np.linalg.lstsq(X,b,rcond=None)[0])
for k in ["conv6_b","attn_q"]:
    print(k,"corr with projection",np.corrcoef(p,w[k])[0,1])
print("corr with conv6 row norm",np.corrcoef(p,np.linalg.norm(w["conv6_w"].reshape(128,-1),axis=1))[0,1])
np.savez("/work/geometry.npz",d=d,dc=dc,p=p,beta=beta,Ac=Ac,Bc=Bc)
