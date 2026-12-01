# WHY: Display class-associated coefficients for individual conv1 filters and compare the uncertain unit pairs using weight-only summaries.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=200)
C=np.asarray(W["conv1_w"])
rgb=C.sum(axis=(2,3))
n=np.sqrt((C*C).sum(axis=(1,2,3)))
frac=np.linalg.norm(rgb,axis=1)/(np.sqrt(15)*n)
inds=np.where(frac>.15)[0]
print("Color-sensitive channels:",inds)
print("Channel RGB-sum directions, normalized:")
for i in inds:
    print(i, np.round(rgb[i]/np.linalg.norm(rgb[i]),3), "bias", round(float(W["conv1_b"][i]),3), "norm",round(n[i],3))
sources=[
    ("/work/path_summaries.npz","positive_normalized"),
    ("/work/bias_scaled_paths.npz","positive_0.5"),
    ("/work/bias_scaled_paths.npz","signed_0.5"),
]
for filename,key in sources:
    D=np.load(filename)[key]
    D=D/np.maximum(np.linalg.norm(D,axis=1,keepdims=True),1e-20)
    print("\n",key,"unit rows, color-channel columns:\n",D[:,inds])
    print("Relative color-direction coefficients (per-channel normalization, DC weighted):\n",D@(rgb/n[:,None]))
    for a,b in ((1,2),(2,3),(3,5),(6,10)):
        d=D[a]-D[b]
        idx=np.argsort(abs(d))[::-1][:10]
        print("Contrast",a,"minus",b,[(int(i),round(d[i],3)) for i in idx])
