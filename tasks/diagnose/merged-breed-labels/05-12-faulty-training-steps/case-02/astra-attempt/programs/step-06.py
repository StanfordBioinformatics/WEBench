# WHY: Compare permitted merge hypotheses through weight-only polynomial and smooth contrasts, controlling for incoming-weight distribution statistics.
import numpy as np
from scipy.stats import skew, kurtosis
z=np.load("/work/weights.npz"); q=np.load("/work/weight_direction_analysis.npz")
A=z["fc1_w"]; V=z["fc2_w"]; b=z["fc1_b"]
opts=q["options"]; groups=[[0,1,3,10],[2,4,7,9],[5,6,8,11]]
y=A.mean(1)
stats={
"fc1_std":A.std(1),"fc1_skew":skew(A,axis=1),"fc1_kurtosis":kurtosis(A,axis=1),
"fc1_bias":b,"fc2_colmean":V.mean(0),"fc2_colstd":V.std(0),
"fc2_colmax":V.max(0),"fc2_colmin":V.min(0)
}
print("Correlations of fc1 row mean with distribution statistics")
for k,v in stats.items(): print(k,round(np.corrcoef(y,v)[0,1],4))
base=np.column_stack([np.ones(128),*[V[g].sum(0) for g in groups]])
bases={
"simple":np.ones((128,1)),
"group":base,
"group,std":np.column_stack([base,stats["fc1_std"],stats["fc2_colstd"]]),
"group,shape":np.column_stack([base,stats["fc1_std"],stats["fc1_skew"],stats["fc1_kurtosis"],stats["fc2_colstd"]]),
"group,shape,bias":np.column_stack([base,stats["fc1_std"],stats["fc1_skew"],stats["fc1_kurtosis"],stats["fc2_colstd"],b]),
}
phi={
"constant":np.ones_like(V),
"linear_positive":1+np.maximum(V,0)/.05,
"exp_.1":np.exp(V/.1),
"exp_.2":np.exp(V/.2),
"sigmoid_.03":1/(1+np.exp(-V/.03)),
"sigmoid_.06":1/(1+np.exp(-V/.06)),
}
for pn,F in phi.items():
    U=[]
    for o in opts:
        u=np.zeros(128)
        for g,t in zip(groups,o):
            if t>=0:
                for c in g:
                    if c!=t: u+=(V[t]-V[c])*F[c]
        U.append(u)
    U=np.asarray(U).T
    for bn,X in bases.items():
        yy=y-X@np.linalg.lstsq(X,y,rcond=None)[0]
        UU=U-X@np.linalg.lstsq(X,U,rcond=None)[0]
        cor=yy@UU/np.linalg.norm(yy)/np.linalg.norm(UU,axis=0)
        ix=np.argsort(cor)[-5:][::-1]
        print(pn,bn,[(tuple(opts[i]),round(cor[i],4)) for i in ix])
