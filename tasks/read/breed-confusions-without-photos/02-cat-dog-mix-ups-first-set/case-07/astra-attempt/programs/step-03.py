# WHY: Project weight-derived filter statistics through weight products to examine texture and colour preferences; no image or network activation is computed.
import numpy as np
from scipy.special import ndtr
W=np.load("/work/weights_copy.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=180)
K=W["conv1_w"]
lum=K.sum(axis=1)
dc=K.sum(axis=(2,3))
cen=lum-lum.mean(axis=(1,2),keepdims=True)
props={}
props["luminance_DC"]=dc.sum(axis=1)
props["red-green_DC"]=dc[:,0]-dc[:,1]
props["red-blue_DC"]=dc[:,0]-dc[:,2]
props["DC_magnitude"]=np.linalg.norm(dc,axis=1)
props["gray_texture"]=np.linalg.norm(cen,axis=(1,2))
props["all_texture"]=np.linalg.norm((K-K.mean(axis=(2,3),keepdims=True)).reshape(32,-1),axis=1)
fy=np.fft.fftfreq(32); fx=np.fft.fftfreq(32)
r=np.hypot(fy[:,None],fx[None,:])
fft=np.fft.fft2(lum,s=(32,32))
for lo,hi in [(0,.1),(.1,.2),(.2,.35),(.35,.71)]:
    props[f"grayfreq_{lo}_{hi}"]=np.sqrt((abs(fft)**2 * ((r>=lo)&(r<hi))).sum(axis=(1,2))/((r>=lo)&(r<hi)).sum())
T={}
for layer in range(2,7):
    A=W[f"conv{layer}_w"]
    if layer==4:
        t=np.zeros((96,96))
        for g in range(4):
            t[g*24:(g+1)*24,g*24:(g+1)*24]=A[g*24:(g+1)*24].sum(axis=(2,3))
        t+=np.eye(96)
    else:
        t=A.sum(axis=(2,3))
    T[layer]=t
for mode in ["linear","biasgate","halfpositive","positive"]:
    M=W["fc2_w"].copy()
    for layer in ["fc1",6,5,4,3,2]:
        if layer=="fc1":
            A=W["fc1_w"]
            b=W["fc1_b"]
            n=np.linalg.norm(A,axis=1)
        else:
            A=T[layer]
            b=W[f"conv{layer}_b"]
            n=np.linalg.norm(W[f"conv{layer}_w"].reshape(len(b),-1),axis=1)
        if mode=="biasgate":
            M=M*ndtr(b/(n+1e-8))
        if mode=="halfpositive": A=np.maximum(A,0)+.5*np.minimum(A,0)
        if mode=="positive": A=np.maximum(A,0)
        M=M@A
    M-=M.mean(axis=0)
    M/=np.linalg.norm(M,axis=1,keepdims=True)
    print("\nMODE",mode)
    for k,v in props.items():
        if "DC" in k and "magnitude" not in k:
            vv=v
        else:
            vv=(v-v.mean())/v.std()
        print(k, M@vv)
    print("cat minus paired dog structural projections (0-4,3-1,5-2,6-7)")
    print(np.array([(M[c]-M[d])@props["gray_texture"] for c,d in [(0,4),(3,1),(5,2),(6,7)]]))
    np.save("/work/path_"+mode+".npy",M)
print("\nConv1 filter properties")
for i in range(32):
    print(i,"RGBdc",dc[i],"texture",props["gray_texture"][i],"bias",W["conv1_b"][i])
