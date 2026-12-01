# WHY: Summarize weight-derived class directions against algebraic color and texture descriptors of conv1 filters.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
V=np.asarray(W["conv1_w"])
lum=V.sum(axis=1)
dc=V.sum(axis=(2,3))
norm=np.linalg.norm(V.reshape(32,-1),axis=1)
# RGB coefficient contrasts are descriptors of the kernels, not image inputs.
redness=(dc[:,0]-dc[:,1])/norm
yellow=(dc[:,1]-dc[:,2])/norm
light=dc.sum(axis=1)/norm
P=np.abs(np.fft.fft2(lum,s=(32,32)))**2
fy=np.fft.fftfreq(32)[:,None]; fx=np.fft.fftfreq(32)[None,:]
rad=np.sqrt(fy**2+fx**2)
den=P.sum(axis=(1,2))
fine=(P*(rad>.32)).sum(axis=(1,2))/den
coarse=(P*(rad<.16)).sum(axis=(1,2))/den
vertical=(P*(fx**2-fy**2)).sum(axis=(1,2))/((P*(fx**2+fy**2)).sum(axis=(1,2))+1e-12)
dc_fraction=(dc**2).sum(axis=1)/15/norm**2
stats=np.stack([redness,yellow,light,fine,coarse,vertical,dc_fraction],axis=1)
print("columns: red-minus-green, green-minus-blue, brightness, fine, coarse, vertical-edge preference, DC fraction")
for f in ["/work/early_backprojections.npz","/work/path_directions.npz"]:
    data=np.load(f)
    for name in data.files:
        C=data[name]
        if C.shape!=(8,32): continue
        C=C-C.mean(axis=0)
        C=C/np.linalg.norm(C,axis=1,keepdims=True)
        Z=C@stats
        print("\n",name)
        print(Z)
        print("pair differences 0-7, 1-6, 2-3, 4-5")
        print(np.array([Z[a]-Z[b] for a,b in [(0,7),(1,6),(2,3),(4,5)]]))
