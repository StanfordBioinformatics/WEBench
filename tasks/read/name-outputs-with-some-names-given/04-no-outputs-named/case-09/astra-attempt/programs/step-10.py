# WHY: Project spectral kernel statistics away from DC colour and common-scale
# weight directions, isolating texture-related weight structure.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=170)
B=np.load("/work/bias_alignments.npz")
K=W["conv1_w"]
L=K.sum(axis=1)/np.sqrt(3)
Z=np.fft.fft2(L,s=(64,64))
f=np.fft.fftfreq(64)
fy,fx=np.meshgrid(f,f,indexing="ij")
r=np.hypot(fx,fy)
metrics=[]
metricnames=[]
for lo,hi in [(0,.0625),(.0625,.125),(.125,.25),(.25,.5),(.5,.72)]:
    mask=(r>=lo)&(r<hi)
    metrics.append(np.sqrt(np.mean(abs(Z[:,mask])**2,axis=1)))
    metricnames.append(f"{lo:g}-{hi:g}")
metrics.append(np.sqrt(np.mean(abs(Z[:,abs(fx)>2*abs(fy)])**2,axis=1)))
metricnames.append("vertical_edges")
metrics.append(np.sqrt(np.mean(abs(Z[:,abs(fy)>2*abs(fx)])**2,axis=1)))
metricnames.append("horizontal_edges")
M=np.column_stack(metrics)
D=np.load("/work/class_weight_directions.npz")["d1"]
bases={
    "DC_only":K.sum(axis=(2,3)),
    "DC_and_scale":np.column_stack([K.sum(axis=(2,3)),np.linalg.norm(K.reshape(32,-1),axis=1)]),
    "DC_scale_biasoffset":np.column_stack([K.sum(axis=(2,3)),np.linalg.norm(K.reshape(32,-1),axis=1),B["before_c2"]])
}
out={}
for name,V in bases.items():
    P=np.eye(32)-V@np.linalg.pinv(V)
    m=P@M
    a=D@m
    a=(a-a.mean(axis=0))/np.maximum(a.std(axis=0),1e-12)
    out[name]=a
    print(name,metricnames)
    print(np.column_stack((np.arange(12),a)))
# Same spectral attributes using the independent spectral-balanced signatures.
N=np.load("/work/normalized_signatures.npz")
for key in ["p0.25_clipFalse","p0.5_clipFalse"]:
    a=N[key]@bases["DC_only"] # only used to report relative color in this normalization
    print(key,"color comparison:\n",a)
    t=N[key]@(np.eye(32)-bases["DC_and_scale"]@np.linalg.pinv(bases["DC_and_scale"]))@M
    t=(t-t.mean(axis=0))/np.maximum(t.std(axis=0),1e-12)
    print(key,"texture:\n",t)
np.savez("/work/texture_residuals.npz",**out)
