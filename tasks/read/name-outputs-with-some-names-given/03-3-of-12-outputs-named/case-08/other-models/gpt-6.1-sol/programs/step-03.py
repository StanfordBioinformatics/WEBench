# WHY: Derive class-to-first-filter associations using fixed algebraic reverse-weight rules.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
def center(x): return x-x.mean(axis=0,keepdims=True)
A=center(W["fc2_w"])
K4=np.zeros((96,96))
for o in range(96):
    K4[o,(o//24)*24:(o//24+1)*24]=W["conv4_w"][o].sum((1,2))
K4+=np.eye(96)
Ks=[W["conv2_w"].sum((2,3)),W["conv3_w"].sum((2,3)),K4,
    W["conv5_w"].sum((2,3)),W["conv6_w"].sum((2,3)),W["fc1_w"]]
Kpos4=np.zeros((96,96))
for o in range(96):
    Kpos4[o,(o//24)*24:(o//24+1)*24]=np.maximum(W["conv4_w"][o],0).sum((1,2))
Kpos4+=np.eye(96)
Kps=[np.maximum(W["conv2_w"],0).sum((2,3)),
     np.maximum(W["conv3_w"],0).sum((2,3)),Kpos4,
     np.maximum(W["conv5_w"],0).sum((2,3)),
     np.maximum(W["conv6_w"],0).sum((2,3)),np.maximum(W["fc1_w"],0)]
results={}
for mode in ["signed","positive_edges","clipped_reverse","centered_clipped","normalized_clipped","normalized_centered"]:
    R=A.copy()
    for K,P in zip(Ks[::-1],Kps[::-1]):
        if mode=="positive_edges":
            R=R@(P/np.maximum(P.sum(1,keepdims=True),1e-12))
        elif mode in ["normalized_clipped","normalized_centered"]:
            Kn=K/np.maximum(np.linalg.norm(K,axis=1,keepdims=True),1e-12)
            R=np.maximum(R,0)@Kn
            if mode=="normalized_centered": R=center(R)
        elif mode=="clipped_reverse":
            R=np.maximum(R,0)@K
        elif mode=="centered_clipped":
            R=center(np.maximum(R,0)@K)
        else: R=R@K
    R=center(R)
    R/=np.maximum(np.linalg.norm(R,axis=1,keepdims=True),1e-12)
    results[mode]=R
    print("\n",mode)
    for i,r in enumerate(R):
        print(i,"highest",[(int(j),round(float(r[j]),3)) for j in np.argsort(-r)[:6]],
              "lowest",[(int(j),round(float(r[j]),3)) for j in np.argsort(r)[:3]])
K=W["conv1_w"]
dc=K.sum((2,3))
lum=K.sum(1)/3
energy=np.sum(K*K,axis=(1,2,3))
dcenergy=np.sum(dc*dc,axis=1)/15
flat=np.sum(lum,axis=(1,2))
chroma=dc[:,0]-dc[:,2]
green=dc[:,1]-(dc[:,0]+dc[:,2])/2
dy=np.sum(np.diff(lum,axis=1)**2,axis=(1,2))
dx=np.sum(np.diff(lum,axis=2)**2,axis=(1,2))
desc=np.stack([flat,chroma,green,dcenergy,energy,dx+dy],axis=1)
desc=(desc-desc.mean(0))/desc.std(0)
print("\nDescriptors: lum DC, R-B DC, green DC, DC energy, filter energy, luminance roughness")
print("filter descriptors:\n",desc)
for mode,R in results.items():
    print(mode,"descriptor associations:\n",np.round(R@desc,2))
np.savez("/work/reverse_channels.npz",**results,descriptors=desc)
