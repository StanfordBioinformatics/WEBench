# WHY: Analyze already-returned EXECUTE results and compare prebuilt candidates.
# This code does not run any part of a network or alter candidate weights.
import numpy as np
import json
R={}
for i in [1,2,3]:
    p=np.load(f'/work/pass_{i}.npz')
    R.update({k:p[k] for k in p.files})
X=np.load('/work/calibration.npy')
T=R['source__outputs']
ht=R['source__hidden']
dt=R['source__decoded']
print("Source means:\n",np.round(T[:,:8],4))
print("Source logvariances:\n",np.round(T[:,8:],4))
rt=np.sum((dt-X)**2,axis=1)
print("Source deterministic reconstruction errors:",rt)
print("Source active hidden units:",(ht>0).sum(1))
reports={}
for m in json.load(open('/work/candidates.json')):
    name=m['name']
    Q=R[name+'__outputs']
    h=R[name+'__hidden']
    dec=R[name+'__decoded']
    dm=Q[:,:8]-T[:,:8]
    dl=Q[:,8:]-T[:,8:]
    K=np.sum(np.expm1(-dl)+dm*dm*np.exp(-Q[:,8:])+dl,axis=1)/16
    r=np.sum((dec-X)**2,axis=1)
    reports[name]={'K':K.tolist(),'mean_K':float(K.mean()),
                   'det_recon_delta':float(np.mean(r-rt)),
                   'mean_mu_squared_error':float(np.mean(np.sum(dm*dm,axis=1)))}
    print(name, "K",np.round(K,6),"mean",K.mean(),
          "det_recon_delta",np.round(r-rt,5),
          "mu_RMSE",np.sqrt(np.mean(dm*dm)),
          "logvar_RMSE",np.sqrt(np.mean(dl*dl)),
          "gate_flips",( (h>0)!=(ht>0)).sum(1))
with open('/work/calibration_report.json','w') as f: json.dump(reports,f,indent=2)
