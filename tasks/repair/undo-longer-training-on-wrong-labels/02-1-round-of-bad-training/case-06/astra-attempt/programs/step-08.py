# WHY: Estimate shared output-weight drift from label contrasts and generic weight statistics, using source-only contrasts as weight-space controls.
import numpy as np
D=np.load("/work/source_weights.npz")
A=D["fc1_w"]; B=D["fc2_w"]; b=D["fc1_b"]
vs=[]
for grp,tgt in [([0,3,6],1),([7,8,10],2)]:
    v=np.zeros(12);v[grp]=-1/3;v[tgt]=1;v/=np.linalg.norm(v);vs.append(v)
v=(vs[0]+vs[1])/np.sqrt(2)
q=v@B
features={"Bmean":B.mean(0),"Bstd":B.std(0),"Astd":A.std(1),
          "Amean":A.mean(1),"bias":b,"bias-minus-Amean":b-A.mean(1)}
np.set_printoptions(precision=5,suppress=True,linewidth=180)
for name,x in features.items():
    xc=x-x.mean()
    print(name,"mean/std",x.mean(),x.std(),"correlations cat dog joint",
          [np.corrcoef(t@B,x)[0,1] for t in [vs[0],vs[1],v]],
          "joint slope",((q-q.mean())@xc)/(xc@xc))
# Orthonormal contrast controls, internal to groups with equal fine-tune labels.
controls=[]
for grp in [[0,3,6],[7,8,10],[4,5,9,11]]:
    for k in range(1,len(grp)):
        e=np.zeros(12);e[grp[:k]]=1/k;e[grp[k]]=-1;e/=np.linalg.norm(e)
        controls.append(e)
controls=np.array(controls)
print("control B contrast means",controls@B.mean(1))
for name,x in features.items():
    xc=x-x.mean()
    co=(controls@B@xc)/(xc@xc)
    print(name,"control slopes",co,"std",co.std())
# A shared output drift can be separated from the cat-versus-dog contrast.
X=np.column_stack([np.ones(128),B.mean(0),B.std(0),A.std(1)])
coef=np.linalg.lstsq(X,np.stack([vs[0]@B,vs[1]@B],axis=1),rcond=None)[0]
print("joint generic-weight regression coefficients: intercept Bmean Bstd Astd\n",coef)
print("X condition",np.linalg.cond(X))
print("q by Bstd quartile")
order=np.argsort(B.std(0))
for inds in np.array_split(order,4):
    print(len(inds),"Bstd",B.std(0)[inds].mean(),"qcat/dog",[(t@B)[inds].mean() for t in vs],
          "Amean",A.mean(1)[inds].mean())
