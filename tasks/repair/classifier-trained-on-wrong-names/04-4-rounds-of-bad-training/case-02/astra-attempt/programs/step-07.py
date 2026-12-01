# WHY: Estimate additive fc2 drift from within-group weight quantiles and quantify a rank-one fc1 correction.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
z=np.load("/work/weights.npz")
A=z["fc1_w"]; a=z["fc1_b"]; B=z["fc2_w"]; b=z["fc2_b"]
groups=[[0,1,5,6],[2,8,10,7],[4,9,11,3]]
levels=np.array([.5,.6,.65,.7,.75,.8,.85,.9,.925,.95,.975])
q=np.quantile(B,levels,axis=1).T
gaps=np.array([q[g[3]]-q[g[:3]].mean(0) for g in groups])
print("quantile levels",levels)
print("receiver-minus-source quantile gaps\n",gaps)
print("half mean gaps:")
for lo,hi in [(.5,.95),(.65,.95),(.75,.95),(.85,.975),(.9,.975)]:
    use=(levels>=lo)&(levels<=hi)
    print(lo,hi,gaps[:,use].mean(1)/2)
# Bootstrap only weight coordinates to show statistical uncertainty of the estimate.
rng=np.random.default_rng(107)
bs=[]
qs=np.linspace(.7,.95,11)
for _ in range(1000):
    ix=rng.integers(0,128,128)
    qq=np.quantile(B[:,ix],qs,axis=1).T
    bs.append([(qq[g[3]]-qq[g[:3]].mean(0)).mean()/2 for g in groups])
print("weight-bootstrap mean / std / 10,90 percentiles",np.mean(bs,0),np.std(bs,0),np.quantile(bs,[.1,.9],axis=0))
r=A.mean(1)
d=np.mean([B[g[3]]-B[g[:3]].mean(0) for g in groups],axis=0)
dc=d-d.mean()
alpha=(r-r.mean())@dc/(dc@dc)
u=alpha*dc
print("fc1 coefficient",alpha,"correction norm",np.linalg.norm(u)*np.sqrt(129))
print("u quantiles",np.quantile(u,[0,.1,.25,.5,.75,.9,1]))
print("corrected fc1 rowmean quantiles",np.quantile(r-u,[0,.1,.25,.5,.75,.9,1]))
print("corrected fc1 bias mean/std/min/max",np.mean(a-u),np.std(a-u),np.min(a-u),np.max(a-u))
print("current/repaired fc1 spectra",np.linalg.svd(A,compute_uv=False)[:10],np.linalg.svd(A-u[:,None],compute_uv=False)[:10])
