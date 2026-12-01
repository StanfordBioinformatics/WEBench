# WHY: Reconstruct missing biases from surviving bias/weight relations, with held-out-bias validation only.
import numpy as np
from itertools import combinations
z=np.load("/work/weights.npz");ini=np.load("/work/initialization.npz")
B=z["W2"];b=z["b2"];C=z["W3"];C0=ini["W3"];c=z["b3"];c0=ini["b3"]
good=np.flatnonzero(np.linalg.norm(B,axis=1)>1);lost=z["lost_units"].astype(int)
known=np.setdiff1d(np.arange(16),lost)
F=np.c_[np.tanh((C-C0)/.1).T@c0,(C-C0).T@c0,np.tanh(C/.1).T@c,
        C0.T@(c-c0),ini["b2"],ini["W2"]@z["b1"],np.linalg.norm(C-C0,axis=0)]
names=["bounded_update_initbias","update_initbias","old_bias_anchor","init_outgoing_bias_update",
       "initial_b2","initial_row_b1_projection","outgoing_update_norm"]
models=[(0,),(1,),(2,),(0,4),(0,5),(0,6),(0,3),(0,4,5),(2,4),(2,5)]
def predict(tr,te,ff,ridge,delta):
    x=F[tr][:,ff];xt=F[te][:,ff]
    m=x.mean(0);s=np.maximum(x.std(0),1e-12);x=(x-m)/s;xt=(xt-m)/s
    y=b-ini["b2"] if delta else b
    ym=y[tr].mean()
    coef=np.linalg.solve(x.T@x+ridge*np.eye(len(ff)),x.T@(y[tr]-ym))
    return xt@coef+ym+(ini["b2"][te] if delta else 0)
records=[];preds={}
for population in ["active","all_intact"]:
    trainbase=good if population=="active" else known
    for ff in models:
        for ridge in [.1,.3,1,3,10]:
            for delta in [False,True]:
                pred=np.array([predict(trainbase[trainbase!=j],[j],ff,ridge,delta)[0] for j in good])
                mse=np.mean((pred-b[good])**2)
                rec=(mse,population,ff,ridge,delta)
                records.append(rec);preds[rec[1:]]=pred
print("best held-out bias forecasts",sorted(records)[:18])
best=min(records)
tr=good if best[1]=="active" else known
bias=predict(tr,lost,best[2],best[3],best[4])
print("chosen predictors",[names[j] for j in best[2]],"RMSE",np.sqrt(best[0]))
print("predicted / actual intact biases",np.c_[good,preds[best[1:]],b[good]])
print("lost biases",bias)
candidate=np.load("/work/joint_anchor_repair.npz")
np.savez("/work/answer.npz",W2_rows=np.asarray(candidate["W2_rows"],dtype=np.float64),b2_rows=np.asarray(bias,dtype=np.float64))
np.savez("/work/bias_validation.npz",pred=preds[best[1:]],final=bias,good=good)
