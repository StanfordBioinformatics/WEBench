# WHY: Inspect first-layer filter geometry and class-relative coefficients, using weights only.
import numpy as np
np.set_printoptions(precision=2,suppress=True,linewidth=160)
C=np.asarray(W["conv1_w"])
P=np.load("/work/path_summaries.npz")
N=np.load("/work/normalized_paths.npz")
for i in [0,1,2,3,8,9,10,12,13,15,19,25,29,31]:
    lum=C[i].mean(0)
    lum/=np.linalg.norm(lum)+1e-12
    print("\nchannel",i,"normalized luminance kernel\n",lum)
    print("RGB DC",C[i].sum((1,2)))
for name,z in [("centered",P["centered"]),("balanced",N["signed_balanced"])]:
    print("\n",name,"cat contrasts")
    for a,b in [(0,6),(3,5),(0,5),(3,6)]:
        d=z[a]-z[b]
        print(a,"minus",b,"positive",[(int(i),round(float(d[i]),3)) for i in np.argsort(d)[-8:][::-1]],
              "negative",[(int(i),round(float(d[i]),3)) for i in np.argsort(d)[:8]])
# Class directions at conv2 identify which composed local filters contribute most.
T=np.load("/work/filter_templates.npz")
K=T["K2"]
for u in [0,3,5,6]:
    d=T["centered_level2"][u]
    ids=np.argsort(d)[-3:][::-1]
    print("\ncat unit",u,"positive conv2 filters",ids)
    for i in ids:
        a=K[i].sum(0);a/=np.max(abs(a))+1e-12
        print("filter",i,"coefficient",round(float(d[i]),3))
        chars=" .:-=+*#%@"
        for row in np.clip(((a+1)*4.5).astype(int),0,9):
            print("".join(chars[t] for t in row))
