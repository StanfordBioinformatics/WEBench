# WHY: Compare normalized weight-only paths and first-layer filter descriptors.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=200)
A=np.array(W["fc2_w"]); A-=A.mean(axis=0)
K={}
for i in (2,3,5,6):
    K[i]=np.asarray(W[f"conv{i}_w"]).sum(axis=(2,3))
R=np.zeros((96,96))
for g in range(4):
    R[g*24:(g+1)*24,g*24:(g+1)*24]=W["conv4_w"][g*24:(g+1)*24].sum(axis=(2,3))
K[4]=R+np.eye(96)
mats=[W["fc1_w"],K[6],K[5],K[4],K[3],K[2]]
K1=np.asarray(W["conv1_w"])
dc=K1.sum(axis=(2,3))
norm=np.linalg.norm(K1,axis=(1,2,3)) if False else np.linalg.norm(K1.reshape(32,-1),axis=1)
dcunit=dc/np.maximum(np.linalg.norm(dc,axis=1,keepdims=True),1e-12)
energy=(K1**2).sum(axis=(1,2,3))
# Fourier power statistics are intrinsic filter descriptors, not evaluations on inputs.
F=np.fft.fft2(K1,s=(32,32),axes=(-2,-1))
freq=np.fft.fftfreq(32)
rr=freq[:,None]**2+freq[None,:]**2
P=(abs(F)**2).sum(axis=1)
spectral=(P*rr).sum(axis=(1,2))/P.sum(axis=(1,2))
desc=np.column_stack([dc,dc.sum(axis=1),dc[:,0]-dc[:,2],spectral,norm])
print("filter descriptors: RGB sums, luminance sum, red-minus-blue sum, spectral centroid, norm")
print(desc)
out={}
for mode in ["row_norm","row_norm_center","positive_center","positive_center_norm","coeff_normalized","coeff_positive_center"]:
    C=A.copy()
    for M in mats:
        T=np.array(M)
        if "positive_center" in mode and mode!="coeff_positive_center":
            T=np.maximum(T,0)
        if mode in ["row_norm_center","positive_center","positive_center_norm","coeff_positive_center"]:
            T-=T.mean(axis=1,keepdims=True)
        if mode not in ["positive_center"]:
            T/=np.maximum(np.linalg.norm(T,axis=1,keepdims=True),1e-12)
        if mode in ["coeff_normalized","coeff_positive_center"]:
            C=np.maximum(C,0)
            C/=np.maximum(np.linalg.norm(C,axis=1,keepdims=True),1e-12)
        C=C@T
        C-=C.mean(axis=0)
        C/=np.linalg.norm(C)
    out[mode]=C
    features=np.column_stack([C@dc, C@dcunit, C@spectral, C@norm])
    features/=np.maximum(features.std(axis=0,keepdims=True),1e-12)
    print("\n",mode,"columns raw RGB, normalized-DC RGB, spectral, norm")
    print(features)
np.savez("/work/normalized_paths.npz",**out)
