# WHY: Compare weight similarities with hand-stated breed traits and supplied groups, without examples or network outputs.
import numpy as np,itertools
w=np.load("/work/weights.npz"); z=np.load("/work/spatial_templates.npz")
# Columns: white, orange, brown, black, long/fluffy coat, size,
# erect ears, elongated muzzle, stockiness, speckling.
traits=np.array([
[.9,.1,.15,.1,0,.7,.2,.2,1,.2],
[.7,.15,.25,.3,.6,.7,0,.9,.25,1],
[.4,.05,.7,.2,.05,.65,0,.85,.3,.9],
[.6,.3,.25,.3,1,.1,0,.3,.4,.15],
[.05,.4,.7,.4,.8,1,0,.55,.85,0],
[.02,.2,.3,.8,0,.1,.9,.5,.15,0],
[.1,.02,.15,1,.85,1,0,.35,1,0],
[.2,.85,.2,.1,1,.05,1,.35,.4,0],
[.01,.05,.1,1,.7,.2,1,.9,.7,0],
[.35,1,.1,.05,.3,.4,1,.5,.4,0],
[.2,.1,.5,.6,0,.45,.4,.1,1,.05],
[.4,.6,.1,.01,1,.5,0,.6,.6,0]])
groups=[[0,1,3],[7,9,11],[2,4,10],[5,6,8]]
g=np.zeros((12,4))
for k,js in enumerate(groups):g[js,k]=1
tc=traits-traits.mean(0)
gc=g-g.mean(0)
def sim(f):
    f=f.reshape(12,-1).astype(float)
    f-=f.mean(0);f/=np.linalg.norm(f,axis=1,keepdims=True)
    return f@f.T
metrics={"fc2":sim(w["fc2_w"]),
         "head":sim((w["fc2_w"]-w["fc2_w"].mean(0))@w["fc1_w"])}
metrics["spatial"]=sum(sim(z[k]) for k in ["positive_layer6","positive_layer5","positive_layer4"])/3
metrics["combined"]=(metrics["fc2"]+metrics["head"]+2*metrics["spatial"])/4
us=[1,2,3,4,5,6,9,10,11]
js=[1,2,3,4,5,6,8,9,10]
p=np.empty((362880,12),np.int8);p[:,0]=7;p[:,7]=11;p[:,8]=0
p[:,us]=np.array(list(itertools.permutations(js)),np.int8)
np.save("/work/trait_permutations.npy",p)
settings={
"traits_equal":np.ones(10),
"shape":np.array([0,0,0,0,2,1,1,1,1,1]),
"coat_shape":np.array([1,1,1,1,2,.5,1,.5,.5,2]),
"colour":np.array([2,2,2,2,1,0,0,0,0,1])
}
for mn,a in metrics.items():
    for sn,tw in settings.items():
        b=(tc*tw)@tc.T
        for gw in [0.,.5,2.]:
            bb=b+gw*(gc@gc.T)
            score=np.zeros(len(p))
            for u in range(12):
                for v in range(u):
                    score+=a[u,v]*bb[p[:,u],p[:,v]]
            idx=np.argsort(score)[-2:][::-1]
            print(mn,sn,"groups",gw,[(round(float(score[k]),3),p[k].tolist()) for k in idx])
np.savez("/work/semantic_prior.npz",traits=traits,groups=g,**metrics)
