# WHY: Measure layerwise class-direction alignment and conv3 spatial components using weight products only.
import numpy as np
w=np.load("/work/weights.npz");a=np.load("/work/algebra.npz")
H=w["fc2_w"]-w["fc2_w"].mean(0)
Ds=[H,H@w["fc1_w"]]
Ds+=[Ds[-1]@a["B"]]
Ds+=[Ds[-1]@a["A"]]
Ds+=[Ds[-1]@(np.eye(96)+.5*a["R"])]
C=w["conv3_w"]
norms=[np.linalg.norm(d,axis=1) for d in Ds]
norms.append(np.linalg.norm(Ds[-1]@C.reshape(96,-1),axis=1))
print("unit, norms through head/fc1/conv6/conv5/conv4/conv3")
print(np.round(np.c_[np.arange(16),np.stack(norms,1)],3))
print("successive gain ratios")
print(np.round(np.stack(norms[1:],1)/np.stack(norms[:-1],1),3))
D=Ds[-1]/np.linalg.norm(Ds[-1],axis=1,keepdims=True)
dc=C.mean((2,3),keepdims=True)
high=C-dc
print("unit, DC ratio, high spatial norm, center norm, off-center norm, horizontal asymmetry norm")
Tc=D@C.reshape(96,-1)
vals=np.c_[np.arange(16),
 np.linalg.norm(D@np.broadcast_to(dc,C.shape).reshape(96,-1),axis=1)/np.linalg.norm(Tc,axis=1),
 np.linalg.norm(D@high.reshape(96,-1),axis=1),
 np.linalg.norm(D@C[:,:,1,1],axis=1),
 np.linalg.norm(D@np.delete(C.reshape(96,64,9),4,axis=2).reshape(96,-1),axis=1),
 np.linalg.norm(D@(C-C[:,:,:,::-1]).reshape(96,-1),axis=1)]
print(np.round(vals,3))
# Normalize Gram by independent incoming and outgoing channel scales.
scales={
 "none":np.ones(96),
 "C3rownorm":np.linalg.norm(C.reshape(96,-1),axis=1),
 "outgoingC5":1/(np.linalg.norm(w["conv5_w"],axis=(0,2,3))+1e-9),
}
for name,s in scales.items():
    Cn=C.reshape(96,-1)/s[:,None]
    print(name,"normalized class-aligned norms",np.round(np.linalg.norm(D@Cn,axis=1)/np.sqrt(np.mean(Cn**2)*576),3))
