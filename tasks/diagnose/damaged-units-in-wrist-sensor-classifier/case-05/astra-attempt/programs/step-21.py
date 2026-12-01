# WHY: Fit and cross-validate frequency-specific transformations between weight tensors, then assess reconstruction stability.
import numpy as np,pickle
from scipy.fft import dct
S=np.load("/work/source.npz");I=np.load("/work/initial.npz")
with open("/work/kernel_reconstruction.pkl","rb") as f:models,results,bands,features,Y,Y0=pickle.load(f)
good=np.array([0,2,4,5,6,7,8,10,11]);bad=np.array([1,3,9])
np.set_printoptions(precision=5,suppress=True,linewidth=160)
# Stability of the leading kernel models.
for band in ["mean","bias"]:
    _,idx=results[band][0];spec,pred,err=models[idx]
    name,norm,rank,inter,lam,initf=spec
    X=features[name].copy()
    if norm:X/=np.linalg.norm(X,axis=0)
    G=X.T@X;G/=np.trace(G)/12
    ev,U=np.linalg.eigh(G);K=(U[:,-rank:]*ev[-rank:])@U[:,-rank:].T if rank else G
    K+=inter
    pr=[]
    for j in good:
        tr=good[good!=j]
        pr.append(initf*Y0[bad]+K[np.ix_(bad,tr)]@np.linalg.solve(K[np.ix_(tr,tr)]+lam*np.eye(8),(Y-initf*Y0)[tr]))
    pr=np.array(pr)[:,:,bands[band]]
    print("jackknife",band,"full",pred[:,bands[band]],"sd",pr.std(0),"range",pr.min(0),pr.max(0))
# Independent per-frequency initialization transforms, pooling nearby frequencies where specified.
F=Y[:,:96].reshape(12,2,48);F0=Y0[:,:96].reshape(12,2,48)
gain_results={}
for c in range(2):
    for k in range(8):
        ans=[]
        for radius in [0,1,2,4]:
            ks=np.arange(max(0 if k==0 else 1,k-radius),min(48,k+radius+1))
            if k==0:ks=np.array([0])
            for cross in [False,True]:
                for intercept in [False,True]:
                    for lam in [0,.001,.01,.03,.1]:
                        errs=[]
                        def fit(tr,te):
                            X=F0[tr][:,:,ks].transpose(0,2,1).reshape(-1,2)
                            T=F[tr,c][:,ks].ravel()
                            Xt=F0[te,:,k]
                            if not cross:X=X[:,[c]];Xt=Xt[:,[c]]
                            if intercept:X=np.c_[X,np.ones(len(X))];Xt=np.c_[Xt,np.ones(len(Xt))]
                            coef=np.linalg.solve(X.T@X+lam*np.eye(X.shape[1]),X.T@T)
                            return Xt@coef
                        for j in good:errs.append(fit(good[good!=j],np.array([j]))[0]-F[j,c,k])
                        ans.append((np.mean(np.square(errs)),(radius,cross,intercept,lam),fit(good,bad),np.array(errs)))
        ans.sort(key=lambda a:a[0]);gain_results[c,k]=ans
        print("gain",c,k,"best",ans[0][:3],"initial MSE",np.mean((F[good,c,k]-F0[good,c,k])**2))
# Mean coefficients: low-dimensional class templates augmented with initialization features.
mean_models=[]
Z=features["DCB"].T
U,s,V=np.linalg.svd(Z,full_matrices=False)
for rank in [1,2,3,4]:
    base=U[:,:rank]*s[:rank];base/=np.sqrt(np.mean(base**2,axis=0))
    for extras in [(),(0,),(48,),(0,48),(0,48,96),(96,)]:
        XX=np.c_[np.ones(12),base,Y0[:,extras]] if extras else np.c_[np.ones(12),base]
        XX/=np.maximum(np.sqrt(np.mean(XX**2,axis=0)),1e-10)
        for regbase in [.001,.03,.1,.3,1]:
            for regextra in [.1,1,3,10,30]:
                reg=np.r_[.001,np.full(rank,regbase),np.full(len(extras),regextra)]
                def fit(tr,te):
                    co=np.linalg.solve(XX[tr].T@XX[tr]+np.diag(reg),XX[tr].T@Y[tr][:,[0,48]])
                    return XX[te]@co
                er=np.array([fit(good[good!=j],[j])[0]-Y[j,[0,48]] for j in good])
                mean_models.append((np.mean(er**2),(rank,extras,regbase,regextra),fit(good,bad),er))
mean_models.sort(key=lambda a:a[0])
print("\naugmented mean models")
for a in mean_models[:10]:print(a[:2],"pred means",a[2]/np.sqrt(48))
with open("/work/initial_gain_models.pkl","wb") as f:pickle.dump((gain_results,mean_models),f)
