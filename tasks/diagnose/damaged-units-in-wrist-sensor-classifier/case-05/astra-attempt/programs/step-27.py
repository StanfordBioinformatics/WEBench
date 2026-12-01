# WHY: Assess mean-weight extrapolation stability and test additional tensor-to-tensor bias-cancellation coordinates.
import numpy as np,pickle,itertools
S=np.load("/work/source.npz");I=np.load("/work/initial.npz")
with open("/work/kernel_reconstruction.pkl","rb") as f:models,results,bands,features,Y,Y0=pickle.load(f)
with open("/work/mean_augment_models.pkl","rb") as f:out,stats,bases=pickle.load(f)
g=np.array([0,2,4,5,6,7,8,10,11]);bad=np.array([1,3,9])
np.set_printoptions(precision=5,suppress=True,linewidth=170)
def design(bn,ns):
    U,s,V=np.linalg.svd(bases[bn].T,full_matrices=False)
    base=U[:,:2]*s[:2];base/=np.sqrt(np.mean(base**2,axis=0))
    ex=dict(stats);ex.update({"PC1sq":base[:,0]**2,"PC2sq":base[:,1]**2,"PCcross":base[:,0]*base[:,1]})
    X=np.c_[np.ones(12),base]
    if ns:X=np.c_[X,np.stack([ex[n] for n in ns],1)]
    X/=np.maximum(np.sqrt(np.mean(X**2,axis=0)),1e-10)
    return X
best=out[0];bn,ns,reg=best[1];X=design(bn,ns);rr=np.r_[.001,.001,.001,np.full(len(ns),reg)]
def fit(X,rr,tr,te):
    co=np.linalg.solve(X[tr].T@X[tr]+np.diag(rr),X[tr].T@Y[tr][:,[0,48]])
    return X[te]@co
preds=np.array([fit(X,rr,g[g!=j],bad) for j in g])/np.sqrt(48)
print("best augmentation",best[1],"LOO mean coefficient errors",best[3]/np.sqrt(48))
print("jackknife missing means min/max/sd",preds.min(0),preds.max(0),preds.std(0))
B=S["W2"];dB=B-I["W2"];C=S["W3"];D=S["W4"]
newstats={}
for name,T,v in [
    ("Bcancel",B,-S["b2"]),("dBcancel",dB,-(S["b2"]-I["b2"])),
    ("Binitcancel",I["W2"],-I["b2"]),("CBcancel",C@B,-S["b3"]),
    ("DCBcancel",D@C@B,-S["b4"])]:
    newstats[name]=np.linalg.lstsq(T,v,rcond=.05)[0]
print("bias-cancellation coordinates\n",np.stack(list(newstats.values()),1))
stats.update(newstats)
candidates=[]
groups=[(n,) for n in newstats]
groups += [(n,m) for n in newstats for m in ["update_bias_slope","out_bias_cos","update_norm","initial_bias"]]
for bn in bases:
    for ns in groups:
        X=design(bn,ns)
        for reg in [.1,1,3,10,30,100]:
            rr=np.r_[.001,.001,.001,np.full(len(ns),reg)]
            er=np.array([fit(X,rr,g[g!=j],[j])[0]-Y[j,[0,48]] for j in g])
            candidates.append((np.mean(er**2),(bn,ns,reg),fit(X,rr,g,bad),er))
candidates.sort(key=lambda a:a[0])
seen=set()
for a in candidates:
    key=a[1][:2]
    if key in seen:continue
    seen.add(key)
    print("MSE",a[0],a[1],"pred means",a[2]/np.sqrt(48))
    if len(seen)>=8:break
with open("/work/mean_extra_models.pkl","wb") as f:pickle.dump((candidates,stats,bases),f)
