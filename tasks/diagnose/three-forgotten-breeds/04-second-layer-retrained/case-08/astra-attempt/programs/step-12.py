# WHY: Compare conv2 channel anomalies with downstream weight-only class directions; no forward evaluation.
import numpy as np
from scipy.special import expit
z=np.load("/work/weights.npz")
a=np.load("/work/channel_analysis.npz")
w=z["conv2_w"].reshape(64,-1)
m2=z["conv2_w"].sum((2,3))
m3,m4,m5,m6=[a[k] for k in ["m3","m4","m5","m6"]]
c=z["fc2_w"]-z["fc2_w"].mean(0)
print("conv2 channel: min, max, negative fraction, skew, conv3 receiving norm")
std=w.std(1)
skew=np.mean(((w-w.mean(1,keepdims=True))/std[:,None])**3,axis=1)
recv=np.sqrt((z["conv3_w"]**2).sum((0,2,3)))
for i in np.argsort(-np.mean(w<0,1))[:16]:
    print(i,np.round([w[i].min(),w[i].max(),np.mean(w[i]<0),skew[i],recv[i]],4))
print("conv3 receiving norm percentiles",np.round(np.percentile(recv,[0,25,50,75,100]),4))
# Static diagonal reweightings depend only on stored biases, not input activations.
directions=[]
for gate_scale in [0.,.5,1.,2.]:
    gate=lambda name: expit(gate_scale*z[name+"_b"])
    d=(c*gate("fc1"))@z["fc1_w"]
    d=(d*gate("conv6"))@m6
    d=(d*gate("conv5"))@m5
    d=(d*gate("conv4"))@(np.eye(96)+.5*m4)
    d=(d*gate("conv3"))@m3
    directions.append(d)
# Remove channel-common component and whiten inter-class direction correlations.
u1=np.linalg.norm(z["conv1_w"].reshape(32,-1),axis=1)
stats={
    "bias":z["conv2_b"],
    "kernel_mean":w.mean(1),
    "kernel_skew":skew,
    "negative_fraction":np.mean(w<0,1),
    "weight_norm":np.linalg.norm(w,axis=1),
    "bias_mean_balance":z["conv2_b"]-np.polyval(np.polyfit(w.mean(1),z["conv2_b"],1),w.mean(1))
}
for scale,d in zip([0,.5,1,2],directions):
    dc=d-d.mean(1,keepdims=True)
    dn=dc/(np.linalg.norm(dc,axis=1,keepdims=True)+1e-10)
    gram=dc@dc.T
    vals,vecs=np.linalg.eigh(gram)
    dw=(vecs*(1/np.sqrt(np.maximum(vals,vals.max()*.02))))@vecs.T@dc
    print("\ngate scale",scale)
    for nm,v in stats.items():
        v=v-v.mean()
        p=dw@v/(np.linalg.norm(v)+1e-12)
        print(nm,np.round(p,3))
    print("channel33 signed directions",np.round(dn[:,33],3))
np.savez("/work/static_directions.npz",directions=np.stack(directions),skew=skew,recv=recv)
print("Pass-file keys",np.load("/work/pass_3.npz").files)
