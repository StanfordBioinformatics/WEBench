# WHY: Compute backward weight associations and first-layer filter statistics; no inputs or network activations are evaluated.
import numpy as np
from scipy.spatial.distance import cdist
np.set_printoptions(precision=3,suppress=True,linewidth=160)
F=np.asarray(W["fc2_w"],float)
F=F-F.mean(0)
A=np.asarray(W["fc1_w"],float)
K={}
for i in range(1,7):
    t=np.asarray(W[f"conv{i}_w"],float)
    k=t.sum((2,3))
    if i==4:
        full=np.zeros((96,96))
        for g in range(4): full[g*24:(g+1)*24,g*24:(g+1)*24]=k[g*24:(g+1)*24]
        k=np.eye(96)+full
    K[i]=k
for mode in ["signed","positive-backward","positive-edges"]:
    R=F.copy()
    save={}
    for name,M in [("g",A),("conv5",K[6]),("conv4",K[5]),("conv3",K[4]),("conv2",K[3]),("conv1",K[2])]:
        if mode=="signed": R=R@M
        elif mode=="positive-backward": R=np.maximum(R,0)@M
        else: R=R@np.maximum(M,0)
        save[name]=R.copy()
        Rc=R-R.mean(0)
        if name in ["g","conv3","conv1"]:
            print(mode,name,"centered cosine\n",np.round(1-cdist(Rc,Rc,"cosine"),2))
    np.savez("/work/assoc_"+mode+".npz",**save)
    print(mode,"RGB weight-product, row-standardized:\n",(R@K[1])/(np.linalg.norm(R,axis=1)[:,None]+1e-12))
t=np.asarray(W["conv1_w"],float)
rgb=t.sum((2,3))
norm=np.linalg.norm(t.reshape(32,-1),axis=1)
dc=np.linalg.norm(rgb,axis=1)/(np.sqrt(15)*norm)
lum=t.sum(1)
print("First layer: id, norm, bias, RGB sums, DC ratio, achromatic energy fraction")
for i in range(32):
    ach=np.linalg.norm(lum[i])/(np.sqrt(3)*norm[i])
    print(i,round(norm[i],3),round(float(W["conv1_b"][i]),3),np.round(rgb[i],3),round(dc[i],3),round(ach,3))
np.savez("/work/weight_summary.npz",F=F,A=A,**{f"K{i}":K[i] for i in K},rgb=rgb,norm=norm,dc=dc)
