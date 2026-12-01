# WHY: Cross-validate symmetric spectral weight transformations as a constrained parameter-only reconstruction prior.
import numpy as np,json,sys
from scipy.linalg import solve_sylvester
sys.path.insert(0,"/work")
from spectral_model import spectral_prior
Z=np.load("/work/reconstruction_data.npz");A=Z["A"];A0=Z["A0"];good=Z["good"];bad=Z["bad"]
w=np.r_[1/(1+(np.arange(48)/2)**2),1/(1+(np.arange(48)/2)**2),1/48]
base={j:spectral_prior(good if j==-1 else good[good!=j],4,.01,False,False) for j in list(good)+[-1]}
def sym_prior(train,nf,ridge,psd,cross,center):
    out=spectral_prior(train,4,.01,False,False)
    groups=[np.r_[np.arange(nf),48+np.arange(nf)]] if cross else [np.arange(nf),48+np.arange(nf)]
    for ix in groups:
        X=A0[np.ix_(train,ix)];Y=A[np.ix_(train,ix)]
        xm=X.mean(0)*center;ym=Y.mean(0)*center
        X=X-xm;Y=Y-ym
        G=X.T@X; H=X.T@Y
        Q=solve_sylvester(G+ridge*np.eye(len(ix)),G+ridge*np.eye(len(ix)),H+H.T+2*ridge*np.eye(len(ix)))
        if psd:
            ev,U=np.linalg.eigh(Q); Q=(U*np.maximum(ev,0))@U.T
        out[:,ix]=(A0[:,ix]-xm)@Q+ym
    return out
records=[]
for nf in [2,3,4,6,8,12,16]:
    for ridge in [.0001,.001,.003,.01,.03,.1,.3,1]:
        for psd in [False,True]:
            for cross in [False,True]:
                for center in [0,1]:
                    out=np.zeros_like(A)
                    for j in good:
                        out[j]=sym_prior(good[good!=j],nf,ridge,psd,cross,center)[j]
                    err=out[good]-A[good]
                    records.append((float(np.mean(err**2@w)),nf,ridge,psd,cross,center,
                                    float(np.mean(err[:,[0,48]]**2)),float(np.mean(err[:,[1,2,3,49,50,51]]**2))))
records.sort()
print("Best symmetric models: score,nfreq,ridge,PSD,crossmodal,center,DCerror,shapeerror")
for r in records[:20]:print(r)
r=records[0]; pred=sym_prior(good,*r[1:6])
print("Best missing lowfreq and bias\n",pred[bad][:,[*range(6),*range(48,54),96]])
json.dump(records,open("/work/symmetric_cv.json","w"))
np.save("/work/symmetric_prior.npy",pred)
import inspect
with open("/work/symmetric_model.py","w") as f:
    f.write("import numpy as np\nfrom scipy.linalg import solve_sylvester\nfrom spectral_model import spectral_prior\nZ=np.load('/work/reconstruction_data.npz');A=Z['A'];A0=Z['A0']\n")
    f.write(inspect.getsource(sym_prior))
