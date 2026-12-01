# WHY: Compare and regress weight tensors against one another to isolate head-alignment patterns.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
U=np.asarray(W["fc1_w"]); V=np.asarray(W["fc2_w"]); b=np.asarray(W["fc1_b"])
K=np.asarray(W["conv6_w"]).reshape(128,-1)
directions={
    "fc1 row mean":U.mean(1),
    "fc1 bias":b,
    "fc1 x conv6 filter norm":U@np.linalg.norm(K,axis=1)/128,
    "fc1 x conv6 bias":U@np.asarray(W["conv6_b"])/128,
    "fc1 x attention weights":U@np.asarray(W["attn_q"])
}
X=np.column_stack([np.ones(128),V.T])
for name,y in directions.items():
    coef=np.linalg.lstsq(X,y,rcond=None)[0]
    res=y-X@coef
    print(name)
    print("coefficients",coef)
    print("R2",1-np.var(res)/np.var(y))
print("Centered fc2 row correlations")
print(np.corrcoef(V))
for group,tgt in [([0,1,3,10],10),([2,4,7,9],7),([5,6,8,11],11)]:
    print("group",group,"target",tgt)
    for c in group:
        d=V[tgt]-V[c]
        print(c,"fraction target larger",np.mean(d>0),"by fc1 mean halves",
              [np.mean(d[ix]>0) for ix in [U.mean(1)<0,U.mean(1)>=0]],
              "quantiles",np.quantile(d,[0,.1,.25,.5,.75,.9,1]))
print("Per-class fc2 upper quantiles")
for c in range(12):
    print(c,np.quantile(V[c],[.7,.8,.85,.9,.95,.975,1]))
