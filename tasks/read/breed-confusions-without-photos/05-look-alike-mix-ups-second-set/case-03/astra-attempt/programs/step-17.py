# WHY: Compare weight-only channel-energy attribution variants and first-layer spectral descriptors.
import numpy as np
K=np.array(W["conv1_w"])
P=np.abs(np.fft.fft2(K,s=(16,16),axes=(-2,-1)))**2
fr=np.fft.fftfreq(16); rr=fr[:,None]**2+fr[None,:]**2
des={}
des["DC-luma"]=K.sum((1,2,3))
des["DC-blue-red"]=K[:,2].sum((1,2))-K[:,0].sum((1,2))
des["DC-red-green"]=K[:,0].sum((1,2))-K[:,1].sum((1,2))
des["edge-energy"]=np.sqrt(((K-K.mean((2,3),keepdims=True))**2).sum((1,2,3)))
des["lowfreq-energy"]=np.sqrt((P[:,:,(rr<.05)]).sum((1,2)))
des["highfreq-energy"]=np.sqrt((P[:,:,(rr>.20)]).sum((1,2)))
des["blue-energy"]=np.sqrt((K[:,2]**2).sum((1,2)))
des["luma-energy"]=np.sqrt((K.mean(1)**2).sum((1,2)))
D=np.stack(list(des.values()),axis=1)
D=(D-D.mean(0))/D.std(0)
F=np.array(W["fc2_w"])
for ids in [[0,1,3,7],[2,4,5,6]]: F[ids]-=F[ids].mean(0)
out={}
for typ in ["possum","signedenergy","energy","posenergy"]:
    mats=[]
    for name in ["fc1_w","conv6_w","conv5_w","conv4_w","conv3_w","conv2_w"]:
        a=np.array(W[name])
        if typ=="possum": m=np.maximum(a,0)
        elif typ=="signedenergy": m=a*np.abs(a)
        elif typ=="energy": m=a*a
        else: m=np.maximum(a,0)**2
        if m.ndim==4: m=m.sum((2,3))
        if name=="conv4_w":
            e=np.zeros((96,96))
            for g in range(4): e[g*24:(g+1)*24,g*24:(g+1)*24]=m[g*24:(g+1)*24]
            m=e+np.eye(96)
        mats.append(m)
    for centered in [False,True]:
        T=F.copy()
        for m in mats:
            m=m/np.maximum(np.linalg.norm(m,axis=1,keepdims=True),1e-12)
            T=T@m
            if centered: T-=T.mean(axis=1,keepdims=True)
            T/=np.maximum(np.linalg.norm(T,axis=1,keepdims=True),1e-12)
        key=typ+("_centered" if centered else "")
        out[key]=T
        print(key,"descriptor order",list(des))
        print(np.round(T@D,2))
np.savez("/work/energy_path_descriptors.npz",**out)
