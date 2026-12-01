# WHY: Compare bias and incoming-weight drift indicators, and quantify unaffected output directions using weights only.
import numpy as np
D=np.load("/work/source_weights.npz")
A=D["fc1_w"]; b=D["fc1_b"]; B=D["fc2_w"]; c=D["fc2_b"]
vs=[]
for grp,tgt in [([0,3,6],1),([7,8,10],2)]:
    v=np.zeros(12);v[grp]=-1/3;v[tgt]=1;v/=np.linalg.norm(v);vs.append(v)
v=(vs[0]+vs[1])/np.sqrt(2); q=v@B; qc=q-q.mean()
a=A.mean(1); ac=a-a.mean()
np.set_printoptions(precision=5,suppress=True,linewidth=180)
for name,x in [
    ("Amean",a),("bias",b),("bias-Amean",b-a),
    ("median",np.median(A,axis=1)),
    ("midrange",(A.min(1)+A.max(1))/2),
    ("middle80 midpoint",(np.quantile(A,.1,axis=1)+np.quantile(A,.9,axis=1))/2)]:
    print(name,"mean/std",x.mean(),x.std(),"q corr",np.corrcoef(x,q)[0,1],
          "q slope",((x-x.mean())@qc)/(qc@qc))
print("bias-Amean correlation",np.corrcoef(b,a)[0,1])
print("bias vs qcat/qdog coeff",np.linalg.lstsq(np.column_stack([np.ones(128),vs[0]@B,vs[1]@B]),b,rcond=None)[0])
print("a vs qcat/qdog coeff",np.linalg.lstsq(np.column_stack([np.ones(128),vs[0]@B,vs[1]@B]),a,rcond=None)[0])
print("qc normalized class projections",B@qc/np.linalg.norm(qc))
print("bias quantiles",np.quantile(b,[0,.05,.1,.25,.5,.75,.9,.95,1]))
# Map incoming-head columns to the fault direction and inspect the shape of that projection.
r=qc@A/(qc@qc)
print("A regresson on qc, mean/std",r.mean(),r.std(),"quantiles",np.quantile(r,[0,.1,.25,.5,.75,.9,1]))
print("correlation with conv6 bias",np.corrcoef(r,D["conv6_b"])[0,1])
print("correlation with conv6 weight means",np.corrcoef(r,D["conv6_w"].mean((1,2,3)))[0,1])
# The last-layer biases are too few for accurate statistical estimation, but show the scale.
print("fault bias contrast",v@c,"cat/dog contrasts",vs[0]@c,vs[1]@c)
