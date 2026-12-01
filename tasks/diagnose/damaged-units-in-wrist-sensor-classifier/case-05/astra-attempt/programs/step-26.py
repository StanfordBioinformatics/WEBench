# WHY: Test small augmentations of the class-template weight mapping using update and bias statistics only.
import numpy as np,pickle,itertools
S=np.load("/work/source.npz");I=np.load("/work/initial.npz")
with open("/work/kernel_reconstruction.pkl","rb") as f:models,results,bands,features,Y,Y0=pickle.load(f)
with open("/work/weighted_models.pkl","rb") as f:wo,wb,new=pickle.load(f)
g=np.array([0,2,4,5,6,7,8,10,11]);bad=np.array([1,3,9])
B=S["W2"];B0=I["W2"];dB=B-B0;db=S["b2"]-I["b2"]
stats={
"update_bias_slope":dB.T@db/(db@db),
"update_bias_cos":dB.T@db/np.linalg.norm(dB,axis=0)/np.linalg.norm(db),
"update_bias_sign":np.sign(dB).T@np.sign(db)/256,
"out_bias_cos":B.T@S["b2"]/np.linalg.norm(B,axis=0)/np.linalg.norm(S["b2"]),
"init_bias_cross":B0.T@I["b2"],
"out_norm":np.linalg.norm(B,axis=0),
"update_norm":np.linalg.norm(dB,axis=0),
"norm_change":np.sum(B*B-B0*B0,axis=0),
"out_mean":B.mean(0),
"update_mean":dB.mean(0),
"initial_HR":Y0[:,0],
"initial_ST":Y0[:,48],
"initial_bias":Y0[:,96]}
np.set_printoptions(precision=5,suppress=True,linewidth=170)
print("statistics for all units")
print(np.c_[np.arange(12),stats["update_bias_slope"],stats["update_bias_cos"],stats["update_bias_sign"]])
out=[]
bases={"DCB":features["DCB"],"Dnorm":new["Dnorm0.5_DCB"]}
for bn,feat in bases.items():
    U,s,V=np.linalg.svd(feat.T,full_matrices=False)
    base=U[:,:2]*s[:2]
    base/=np.sqrt(np.mean(base**2,axis=0))
    ex=dict(stats)
    ex.update({"PC1sq":base[:,0]**2,"PC2sq":base[:,1]**2,"PCcross":base[:,0]*base[:,1]})
    names=list(ex)
    groups=[()]+[(n,) for n in names]+list(itertools.combinations(names,2))
    for ns in groups:
        X=np.c_[np.ones(12),base]+0
        if ns:X=np.c_[X,np.stack([ex[n] for n in ns],1)]
        X/=np.maximum(np.sqrt(np.mean(X**2,axis=0)),1e-10)
        for reg in [.1,1,3,10,30,100]:
            rr=np.r_[.001,.001,.001,np.full(len(ns),reg)]
            def fit(tr,te):
                co=np.linalg.solve(X[tr].T@X[tr]+np.diag(rr),X[tr].T@Y[tr][:,[0,48]])
                return X[te]@co
            er=np.array([fit(g[g!=j],[j])[0]-Y[j,[0,48]] for j in g])
            out.append((np.mean(er**2),(bn,ns,reg),fit(g,bad),er))
out.sort(key=lambda a:a[0])
seen=set()
for a in out:
    bn,ns,reg=a[1]
    if (bn,ns) in seen:continue
    seen.add((bn,ns))
    print("MSE",a[0],a[1],"pred means",a[2]/np.sqrt(48))
    if len(seen)>=15:break
with open("/work/mean_augment_models.pkl","wb") as f:pickle.dump((out,stats,bases),f)
