# WHY: Estimate and cross-validate spectral weight transformations from intact rows only.
import numpy as np
from scipy.linalg import block_diag
Z=np.load("/work/reconstruction_data.npz")
A=Z["A"]; A0=Z["A0"]; good=Z["good"]; bad=Z["bad"]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
weights=np.r_[1/(1+(np.arange(48)/2)**2),1/(1+(np.arange(48)/2)**2),1/48]
groups={"DC":[0,48],"low":[*range(6),*range(48,54)],
        "mid":[*range(6,16),*range(54,64)],"high":[*range(16,48),*range(64,96)],"bias":[96]}
def spectral_prior(train,bw,ridge,cross,intercept):
    out=np.zeros_like(A)
    for k in range(48):
        kk=np.arange(48)
        wk=np.exp(-.5*((kk-k)/max(bw,.001))**2)
        use=wk>1e-5
        for m in range(2):
            cols=[m*48]
            if cross:cols.append((1-m)*48)
            x=np.stack([A0[train[:,None],q+kk[use][None,:]].ravel() for q in cols],axis=1)
            xx=np.stack([A0[:,q+k] for q in cols],axis=1)
            if intercept:
                x=np.c_[x,np.ones(len(x))*.1]
                xx=np.c_[xx,np.ones(12)*.1]
            y=A[train[:,None],m*48+kk[use][None,:]].ravel()
            ww=np.tile(wk[use],len(train))
            reg=ridge*np.eye(x.shape[1])
            prior=np.zeros(x.shape[1]);prior[0]=1
            coef=np.linalg.solve(x.T@(ww[:,None]*x)+reg,x.T@(ww*y)+reg@prior)
            out[:,m*48+k]=xx@coef
    # Bias prior uses the recovered bias and an intercept, not a network activation.
    x=np.c_[A0[train,96],np.ones(len(train))*.1]
    coef=np.linalg.solve(x.T@x+ridge*np.eye(2),x.T@A[train,96]+ridge*np.array([1.,0.]))
    out[:,96]=np.c_[A0[:,96],np.ones(12)*.1]@coef
    return out
records=[]
for bw in [0,.5,1,2,4,8,16,100]:
    for ridge in [0.0001,.001,.003,.01,.03,.1,.3,1]:
        for cross in [False,True]:
            for intercept in [False,True]:
                pred=np.zeros_like(A)
                for j in good:
                    pred[j]=spectral_prior(good[good!=j],bw,ridge,cross,intercept)[j]
                err=pred[good]-A[good]
                stats=[float(np.mean(err[:,ix]**2)) for ix in groups.values()]
                records.append((float(np.mean(err**2@weights)),bw,ridge,cross,intercept,*stats))
records.sort()
print("Best: score, bandwidth, ridge, crossmodal, intercept, DC, low, mid, high, bias")
for r in records[:20]:print(r)
for gi,gn in enumerate(groups):
    print("Best",gn,sorted(records,key=lambda r:r[5+gi])[:2])
r=records[0]
pred=spectral_prior(good,*r[1:5])
print("Predicted missing rows: HR/steps first6 DCT and bias\n",pred[bad][:,[*range(6),*range(48,54),96]])
np.save("/work/spectral_prior.npy",pred)
import json,inspect
json.dump(records,open("/work/spectral_cv.json","w"))
with open("/work/spectral_model.py","w") as f:
    f.write("import numpy as np\nZ=np.load('/work/reconstruction_data.npz')\nA=Z['A'];A0=Z['A0']\n")
    f.write(inspect.getsource(spectral_prior))
