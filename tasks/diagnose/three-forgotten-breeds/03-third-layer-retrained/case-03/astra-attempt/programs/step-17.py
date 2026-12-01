# WHY: Compare normalized, weight-derived class supports against conv3-only filter statistics.
import numpy as np
from scipy.special import ndtr
w=np.load("/work/weights.npz"); alg=np.load("/work/algebra.npz")
A=w["conv3_w"]; R=A.reshape(96,-1)
rnorm=np.linalg.norm(R,axis=1)
B4,B5,B6=alg["B4"],alg["B5"],alg["B6"]
F1,F2=w["fc1_w"],w["fc2_w"]
features={
 "bias/norm":w["conv3_b"]/rnorm,
 "mean/norm":R.mean(1)/rnorm,
 "norm":rnorm,
 "spatial_DC_fraction":np.sum(A.sum((2,3))**2,axis=1)/(9*rnorm**2),
 "spatial_roughness":(np.sum(np.diff(A,axis=2)**2,axis=(1,2,3))+np.sum(np.diff(A,axis=3)**2,axis=(1,2,3)))/rnorm**2,
 "positive_mass_ratio":np.maximum(R,0).sum(1)/(np.abs(R).sum(1)+1e-9),
}
for m in [.1,.25,.5,1.]:
    # This is a filter threshold ratio, not an evaluated hidden activation.
    features[f"threshold_m{m}"]=(w["conv3_b"]+m*R.sum(1))/rnorm
    features[f"threshold_tail_m{m}"]=ndtr(features[f"threshold_m{m}"])
metrics=[]; labels=[]
for res in [.25,.5,1.]:
 for base in ["positive","signed","contrast"]:
    p=np.maximum(F2,0)
    if base=="positive": d=p.copy()
    elif base=="signed": d=F2.copy()
    else: d=F2-F2.mean(0)
    for M in [F1,B6,B5,np.eye(96)+res*B4]:
        support=p>0
        d=(d*support)@M
        p=np.maximum(p@M,0)
    for finalgate in [False,True]:
        z=d*(p>0) if finalgate else d
        if base=="positive": z=np.maximum(z,0)
        z/=np.abs(z).sum(1,keepdims=True)+1e-12
        labels.append(f"{base}_res{res}_gate{finalgate}")
        metrics.append(np.stack([z@v for v in features.values()],1))
metrics=np.array(metrics)
print("Features:",list(features))
for i,label in enumerate(labels):
    print(label)
    M=metrics[i]
    M=(M-M.mean(0))/(M.std(0)+1e-12)
    print(np.round(M,2))
np.savez("/work/normalized_support_metrics.npz",metrics=metrics,labels=np.array(labels),features=np.array(list(features)))
