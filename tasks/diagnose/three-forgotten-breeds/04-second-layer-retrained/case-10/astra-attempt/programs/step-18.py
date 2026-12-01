# WHY: Compare class-directed weight inhibition across layers, using untouched layers as structural controls.
import numpy as np
from scipy.stats import rankdata
W=np.load("/work/weights.npz")
S={i:W[f"conv{i}_w"].sum(axis=(2,3)) for i in range(1,7)}
R0=np.zeros((96,96))
for g in range(4): R0[g*24:(g+1)*24,g*24:(g+1)*24]=S[4][g*24:(g+1)*24]
H=W["fc2_w"]-W["fc2_w"].mean(axis=0)
np.set_printoptions(precision=3,suppress=True,linewidth=180)
for leak in [0,.25,1]:
    paths={}
    d=H.copy()
    for layer,a in [(0,W["fc1_w"]),(6,S[6]),(5,S[5]),(4,np.eye(96)+R0),(3,S[3])]:
        d=(np.maximum(d,0)+leak*np.minimum(d,0))@a
        d-=d.mean(axis=0)
        d/=np.linalg.norm(d,axis=1,keepdims=True)+1e-12
        paths[{0:6,6:5,5:4,4:3,3:2}[layer]]=d.copy()
    print("\nLeak",leak)
    for bf in [0,2,4]:
        sc=[]
        for i in [2,3,4,5,6]:
            d=np.maximum(paths[i],0)
            d/=d.sum(axis=1,keepdims=True)+1e-12
            inh=-(S[i].sum(axis=1)+bf*W[f"conv{i}_b"])/(np.linalg.norm(S[i],axis=1)+1e-12)
            score=d@((inh-inh.mean())/(inh.std()+1e-12))
            sc.append(score)
            print("biasfactor",bf,"layer",i,"score",score,"highest",np.argsort(-score)[:4])
        sc=np.array(sc)
        difference=sc[0]-sc[1:].mean(axis=0)
        print("conv2 minus untouched-layer mean",difference, "highest",np.argsort(-difference)[:6])
