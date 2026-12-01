# WHY: Analyze spatial weight structure, channel sums, and singular spectra for a weight-only layer-collapse design.
import numpy as np
w = np.load("/work/source_weights.npz")
np.set_printoptions(precision=3, suppress=True, linewidth=150)
for i in range(1,7):
    a=w[f"conv{i}_w"]; b=w[f"conv{i}_b"]
    dc=a.sum(axis=(2,3))
    s=np.linalg.svd(a.reshape(a.shape[0],-1),compute_uv=False)
    sd=np.linalg.svd(dc,compute_uv=False)
    energy=(a*a).sum(axis=(0,1))
    print("\nLAYER",i)
    print("spatial squared norms:\n",energy)
    print("DC norm / full norm",np.linalg.norm(dc)/np.linalg.norm(a))
    print("rank variance 4/8/16/32:",[np.sum(s[:r]**2)/np.sum(s**2) for r in (4,8,16,32)])
    print("DC rank variance 4/8/16:",[np.sum(sd[:r]**2)/np.sum(sd**2) for r in (4,8,16)])
    print("bias quartiles",np.quantile(b,[0,.25,.5,.75,1]))
    print("DC row sum quartiles",np.quantile(dc.sum(axis=1),[0,.25,.5,.75,1]))
    print("spatial DC align fraction",np.linalg.norm(dc)**2/(a.shape[2]*a.shape[3]*np.linalg.norm(a)**2))
a=w["fc1_w"]; b=w["fc1_b"]
print("\nfc1 row sums:",a.sum(axis=1))
print("fc1 positive fraction by row:",(a>0).mean(axis=1))
print("fc1 bias:",b)
print("fc2 class row sums:",w["fc2_w"].sum(axis=1))
print("fc2 bias:",w["fc2_b"])
a=w["conv1_w"]
dc=a.sum(axis=(2,3))
print("\nconv1 RGB sums:\n",dc)
print("conv1 bias:",w["conv1_b"])
print("conv1 norm:",np.sqrt((a*a).sum(axis=(1,2,3))))
print("conv1 per-filter DC fraction:",(dc*dc).sum(axis=1)/(15*(a*a).sum(axis=(1,2,3))))
