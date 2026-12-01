# WHY: Measure first-layer spectral properties and compare class-specific, centered weight-energy paths.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=170)
K=W["conv1_w"]
lum=K.sum(axis=1)/np.sqrt(3)
spec=np.abs(np.fft.fft2(lum,s=(32,32),axes=(-2,-1)))**2
f=np.fft.fftfreq(32); radius=np.sqrt(f[:,None]**2+f[None,:]**2)
en=(K*K).sum(axis=(1,2,3))
lum_energy=(lum*lum).sum(axis=(1,2))/en
high=(spec*(radius>.30)).sum(axis=(1,2))/np.maximum(spec.sum(axis=(1,2)),1e-12)*lum_energy
low=(spec*(radius<.15)).sum(axis=(1,2))/np.maximum(spec.sum(axis=(1,2)),1e-12)*lum_energy
dc=K.sum(axis=(2,3))
color_dc=((dc*dc).sum(axis=1)-dc.sum(axis=1)**2/3)/15/en
desc=np.stack([color_dc,lum_energy,high,low],axis=1)
desc=(desc-desc.mean(axis=0))/desc.std(axis=0)
F=W["fc2_w"]-W["fc2_w"].mean(axis=0)
F-=F.mean(axis=1,keepdims=True)
outs={}
for power in [1.,1.5,2.,2.5,3.]:
    for kind in ["abs","pos"]:
        D=F.copy()
        mats=[W["fc1_w"]]
        for n in [6,5,4,3,2]:
            A=W[f"conv{n}_w"].copy()
            if n==4:
                B=np.zeros((96,96,3,3))
                for g in range(4): B[g*24:(g+1)*24,g*24:(g+1)*24]=A[g*24:(g+1)*24]
                B[:,:,1,1]+=np.eye(96);A=B
            mats.append(A)
        for A in mats:
            A=np.abs(A)**power if kind=="abs" else np.maximum(A,0)**power
            if A.ndim==4: A=A.sum(axis=(2,3))
            A/=np.maximum(A.sum(axis=1,keepdims=True),1e-15)
            D=D@A
            D-=D.mean(axis=1,keepdims=True)
            D/=np.maximum(np.linalg.norm(D,axis=1,keepdims=True),1e-15)
        stats=D@desc
        key=f"{kind}{power}";outs[key]=D
        print(key,"cat rows [1,3,7]: opponent color, luminance energy, high frequency, low frequency")
        print(stats[[1,3,7]])
        print("cat path cosines 1-3,1-7,3-7:",np.round([D[1]@D[3],D[1]@D[7],D[3]@D[7]],3))
np.savez("/work/spectral_energy_paths.npz",**outs,descriptors=desc)
