# WHY: Inspect selected weight-product templates and their weight-space neighbours.
import numpy as np
Z=np.load("/work/source_weights.npz")
A=np.load("/work/all_kernel_metrics.npz")
H=A["headkernels"]
K=np.load("/work/weight_metrics.npz")["K"]
d=Z["fc2_w"][1]-Z["fc2_w"][0]
chars=" .:-=+*#%@"
for i in [9,41,92,122,106,120,127]:
    lum=H[i].sum(axis=0)/np.sqrt(3)
    low=np.pad(lum,((0,1),(0,3))).reshape(24,4,24,4).mean(axis=(1,3))
    low/=max(abs(low.min()),abs(low.max()))
    print("HEAD",i,"d",d[i])
    for row in low:
        print("".join(chars[int(np.clip((v+1)*4.5,0,9))] for v in row))
    pos=np.where(d>.15)[0]; neg=np.where(d<-.15)[0]
    pp=pos[np.argsort(K[i,pos])[-7:][::-1]]
    nn=neg[np.argsort(K[i,neg])[-4:][::-1]]
    print("dog neighbours",pp.tolist(),np.round(K[i,pp],3))
    print("cat neighbours",nn.tolist(),np.round(K[i,nn],3))
