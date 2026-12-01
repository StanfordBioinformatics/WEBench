# WHY: Measure convolution-filter spectra and class-dependent connection profiles,
# using only weight tensors, to look for texture and colour distinctions.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
C=np.array(W["conv1_w"])
print("Conv1 achromatic kernels:")
for i in range(32):
    print(i,np.round(C[i].mean(axis=0),2).tolist())
# Spectral descriptors of each input filter.
ff=np.fft.fft2(C,s=(32,32),axes=(-2,-1))
grey=np.abs(ff.sum(axis=1)/np.sqrt(3))**2
rg=np.abs((ff[:,0]-ff[:,1])/np.sqrt(2))**2
yb=np.abs((ff[:,0]+ff[:,1]-2*ff[:,2])/np.sqrt(6))**2
fy=np.fft.fftfreq(32)[:,None]; fx=np.fft.fftfreq(32)[None,:]
r=np.sqrt(fx*fx+fy*fy)
bands=[r<.1,(r>=.1)&(r<.25),r>=.25]
desc=np.column_stack([grey[:,m].sum(axis=1) for m in bands]+
                     [rg.sum(axis=(1,2)),yb.sum(axis=(1,2)),
                      np.sum(grey*fx**2,axis=(1,2)),np.sum(grey*fy**2,axis=(1,2))])
desc/=np.maximum(desc[:,:5].sum(axis=1,keepdims=True),1e-20)
print("Conv1 descriptors: grey low/mid/high, RG, YB, x/y frequency moments\n",desc)
a=np.array(W["fc2_w"]);a-=a.mean(axis=0)
K4=np.zeros((96,96))
profiles={}
for mode in ["signed","positive","square","absolute"]:
    mats={}
    for i in range(2,7):
        w=np.array(W[f"conv{i}_w"])
        if mode=="signed": m=w.sum(axis=(2,3))
        elif mode=="positive":m=np.maximum(w,0).sum(axis=(2,3))
        elif mode=="square":m=(w*w).sum(axis=(2,3))
        else:m=np.abs(w).sum(axis=(2,3))
        m/=np.maximum(np.abs(m).sum(axis=1,keepdims=True),1e-20)
        if i==4:
            z=np.eye(96)
            for g in range(4):
                z[g*24:(g+1)*24,g*24:(g+1)*24]+=m[g*24:(g+1)*24]
            m=z
        mats[i]=m
    for top in ["signed","positive"]:
        d=a@W["fc1_w"]
        if top=="positive":d=np.maximum(d,0)
        # Contrast-normalize at each layer to prevent the common path mode
        # from overwhelming differences between classifier rows.
        for i in [6,5,4,3,2]:
            d=d-d.mean(axis=1,keepdims=True)
            d=d@mats[i]
            d/=np.maximum(np.linalg.norm(d,axis=1,keepdims=True),1e-20)
        profiles[mode+"_"+top]=d
        z=d@desc
        z=(z-z.mean(axis=0))/np.maximum(z.std(axis=0),1e-20)
        print(mode,top,"standardized spectral profile:\n",z)
np.savez("/work/filter_profiles.npz",desc=desc,**profiles)
