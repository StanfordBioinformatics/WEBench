# WHY: Fit and cross-validate shared covariance models between weight tensors, with no behavioral targets.
import numpy as np,json
from scipy.optimize import minimize
Z=np.load("/work/reconstruction_data.npz");X=np.load("/work/extra_features.npz")
A=Z["A"];A0=Z["A0"];good=Z["good"];bad=Z["bad"]
def features(F,rank,constant):
    _,s,vt=np.linalg.svd(F,full_matrices=False)
    T=vt[:rank].T*np.sqrt(12)
    return np.c_[T,np.ones(12)] if constant else T
def ard_predict(T,train,cols,penalty):
    Y=A[np.ix_(train,cols)];Y0=A0[np.ix_(train,cols)]
    F=T[train];n,m=Y.shape;d=F.shape[1]
    scale=max(float(np.mean(Y**2)),1e-5)
    def objective(p):
        v=np.exp(p[:d])*scale; noise=np.exp(p[d])*scale;alpha=p[-1]
        K=(F*v)@F.T+noise*np.eye(n)
        sign,ld=np.linalg.slogdet(K);Ki=np.linalg.inv(K)
        residual=Y-alpha*Y0;Zz=Ki@residual
        val=.5*m*ld+.5*np.sum(residual*Zz)
        H=m*Ki-Zz@Zz.T
        grad=np.r_[.5*v*np.sum(F*(H@F),axis=0),.5*noise*np.trace(H),-np.sum(Y0*Zz)]
        # Mild variance shrinkage prevents single-direction variance explosions.
        val+=penalty*np.sum(np.exp(p[:d]))+.5*penalty*(alpha-1)**2
        grad[:d]+=penalty*np.exp(p[:d]);grad[-1]+=penalty*(alpha-1)
        return val,grad
    p0=np.r_[np.full(d,-np.log(d)),0.,1.]
    opt=minimize(objective,p0,jac=True,method="L-BFGS-B",
                 bounds=[(-10,4)]*d+[(-5,3),(-1,5)],
                 options={"maxiter":180,"ftol":1e-9})
    p=opt.x;v=np.exp(p[:d])*scale;noise=np.exp(p[d])*scale;alpha=p[-1]
    K=(F*v)@F.T+noise*np.eye(len(train))
    pred=alpha*A0[:,cols]+(T*v)@F.T@np.linalg.solve(K,Y-alpha*Y0)
    return pred,(alpha,noise,v.tolist(),bool(opt.success))
groups={"HRshape":np.arange(1,6),"StepShape":np.arange(49,54),
        "HRmid":np.arange(6,16),"StepMid":np.arange(54,64),
        "HRhigh":np.arange(16,48),"StepHigh":np.arange(64,96)}
bases={"ECB":Z["F_ECB"],"CB":Z["F_CB"],"CdB":Z["F_CdB"],"CBwhite":X["F_CB_Bwhite0.5"]}
results={gn:[] for gn in groups};forecasts={}
for bn,F in bases.items():
    for rank in [4,6,9,12]:
        for constant in [False,True]:
            T=features(F,rank,constant)
            for penalty in [.3,3]:
                for gn,cols in groups.items():
                    outer=np.zeros((12,len(cols)))
                    for j in good:
                        outer[j]=ard_predict(T,good[good!=j],cols,penalty)[0][j]
                    loss=float(np.mean((outer[good]-A[np.ix_(good,cols)])**2))
                    results[gn].append((loss,bn,rank,constant,penalty))
for gn,rr in results.items():
    rr.sort();print(gn,rr[:5])
    r=rr[0];T=features(bases[r[1]],r[2],r[3])
    pred,pars=ard_predict(T,good,groups[gn],r[4])
    forecasts[gn]=pred
    print("best missing",pred[bad],"parameters",pars)
json.dump(results,open("/work/ard_cv.json","w"))
np.savez("/work/ard_prediction.npz",**forecasts)
import inspect
with open("/work/ard_model.py","w") as f:
    f.write("import numpy as np\nfrom scipy.optimize import minimize\nZ=np.load('/work/reconstruction_data.npz');A=Z['A'];A0=Z['A0']\n")
    f.write(inspect.getsource(features));f.write(inspect.getsource(ard_predict))
