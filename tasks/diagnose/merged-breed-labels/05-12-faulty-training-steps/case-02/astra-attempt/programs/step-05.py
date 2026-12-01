# WHY: Test the robustness of merge-direction alignment using only head weights and resampling of hidden-unit weight coordinates.
import numpy as np, itertools
from scipy.stats import trim_mean
z=np.load("/work/weights.npz")
A=z["fc1_w"]; V=z["fc2_w"]; b=z["fc1_b"]
groups=[[0,1,3,10],[2,4,7,9],[5,6,8,11]]
opts=[o for o in itertools.product(*[[-1]+g for g in groups]) if o!=(-1,-1,-1)]
D=[]
for o in opts:
    d=np.zeros(12)
    for g,t in zip(groups,o):
        if t>=0:
            d[g]-=1
            d[t]+=4
    D.append(d)
D=np.asarray(D)
U=(D@V).T
summaries={"mean":A.mean(1),"median":np.median(A,1),
           "trimmed10":trim_mean(A,.1,axis=1),"trimmed25":trim_mean(A,.25,axis=1)}
bases={
"intercept":np.ones((128,1)),
"group trends":np.column_stack([np.ones(128),*[V[g].sum(0) for g in groups]]),
"group trends + bias":np.column_stack([np.ones(128),*[V[g].sum(0) for g in groups],b]),
"group trends + norm":np.column_stack([np.ones(128),*[V[g].sum(0) for g in groups],V.std(0),np.linalg.norm(A,axis=1)]),
}
np.set_printoptions(precision=5,suppress=True)
for bn,X in bases.items():
    P=np.eye(128)-X@np.linalg.pinv(X)
    for sn,y0 in summaries.items():
        y=P@y0
        for scale in [np.inf,.2,.4]:
            U0=U if np.isinf(scale) else np.tanh(U/scale)
            R=P@U0
            cor=(y@R)/(np.linalg.norm(y)*np.linalg.norm(R,axis=0))
            ids=np.argsort(cor)[-3:][::-1]
            print(bn,sn,"scale",scale,[(opts[i],round(cor[i],4)) for i in ids])
# Bootstrap the predeclared linear direction comparison with group-wide trends removed.
rng=np.random.default_rng(18473)
X=bases["group trends"]; y=summaries["mean"]
wins=np.zeros(len(opts),int)
for _ in range(2000):
    ids=rng.integers(0,128,128)
    xx=X[ids]; yy=y[ids]; uu=U[ids]
    yy=yy-xx@np.linalg.lstsq(xx,yy,rcond=None)[0]
    uu=uu-xx@np.linalg.lstsq(xx,uu,rcond=None)[0]
    cor=yy@uu/np.linalg.norm(uu,axis=0)
    wins[np.argmax(cor)]+=1
print("Bootstrap winners")
for i in np.argsort(wins)[-12:][::-1]:
    print(opts[i],wins[i]/2000)
print("Bootstrap marginal group frequencies")
for k,g in enumerate(groups):
    print(k,[(t,sum(w for o,w in zip(opts,wins) if o[k]==t)/2000) for t in [-1]+g])
np.savez("/work/weight_direction_analysis.npz",D=D,options=np.asarray(opts),U=U,wins=wins)
