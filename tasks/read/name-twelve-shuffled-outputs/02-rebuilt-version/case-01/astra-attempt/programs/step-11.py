# WHY: Independently summarize class-to-filter associations using normalized
# positive and squared weight paths; these are weight statistics, not responses.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
F=W["fc2_w"]-W["fc2_w"].mean(0)
K1=W["conv1_w"]
# Filter descriptors: spatial roughness, luminance DC, chromatic DC, orientation.
Lum=K1.sum(1)
total=np.sum(K1*K1,(1,2,3))
dc=K1.sum((2,3))
rough=(np.sum(np.diff(Lum,axis=1)**2,(1,2))+np.sum(np.diff(Lum,axis=2)**2,(1,2)))/(np.sum(Lum*Lum,(1,2))+1e-12)
dcfrac=np.sum(dc*dc,1)/(15*total)
lumdc=dc.sum(1)/np.sqrt(total)
warm=(dc[:,0]-dc[:,2])/np.sqrt(total)
green=(dc[:,1]-(dc[:,0]+dc[:,2])/2)/np.sqrt(total)
desc=np.stack([rough,dcfrac,lumdc,warm,green],1)
def trans(K,mode):
    if mode=="square": A=np.sum(K*K,axis=tuple(range(2,K.ndim))) if K.ndim>2 else K*K
    else: A=np.maximum(K,0).sum(axis=tuple(range(2,K.ndim))) if K.ndim>2 else np.maximum(K,0)
    return A/(A.sum(1,keepdims=True)+1e-12)
for mode in ["square","positive"]:
    A=np.maximum(F,0)**(2 if mode=="square" else 1)
    A=A/(A.sum(1,keepdims=True)+1e-12)
    A=A@trans(W["fc1_w"],mode)
    for l in [6,5,4,3,2]:
        K=trans(W[f"conv{l}_w"],mode)
        if l==4:
            T=np.eye(96)
            for g in range(4): T[g*24:(g+1)*24,g*24:(g+1)*24]+=K[g*24:(g+1)*24]
            K=T/2
        A=A@K
    R=A@desc
    R=(R-R.mean(0))/(R.std(0)+1e-12)
    print(mode,"standardized [roughness,DCfraction,luminanceDC,warmDC,greenDC]\n",R)
    U=A-A.mean(0)
    print("top excess input filters")
    for u in range(12):
        print(u,np.argsort(U[u])[-5:][::-1])
# More directly, use spatial dictionary coefficients and the same filter descriptors.
H=np.load("/work/full_templates.npz")["h1"].mean((2,3))
H/=H.sum(1,keepdims=True)
R=H@desc;R=(R-R.mean(0))/(R.std(0)+1e-12)
print("spatial dictionary descriptors\n",R)
np.savez("/work/filter_descriptors.npz",descriptors=desc,dictionary_summary=R)
