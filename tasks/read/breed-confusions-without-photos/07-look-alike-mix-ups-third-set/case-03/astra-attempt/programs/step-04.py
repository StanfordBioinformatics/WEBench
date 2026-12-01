# WHY: Backproject output weight directions, clipping only the derived directions, to inspect early-filter preferences.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
C=[0,1,3,4]; T=[2,5,6,7]
H=W["fc2_w"].copy()
for ix in [C,T]:
    H[ix]-=H[ix].mean(axis=0)
K=W["conv1_w"]
rgb=K.sum(axis=(2,3))
lum=K.mean(axis=1)
dc=lum.sum(axis=(1,2))
ac=np.sqrt(np.sum((lum-lum.mean(axis=(1,2),keepdims=True))**2,axis=(1,2)))
chroma=np.sqrt(np.sum((K-K.mean(axis=1,keepdims=True))**2,axis=(1,2,3)))
desc=np.column_stack([dc,ac,chroma,rgb[:,0]-rgb[:,2],rgb[:,1]-(rgb[:,0]+rgb[:,2])/2])
print("conv1 descriptors [DC, spatial, chromatic, R-B, green-opponent]\n",desc)
for norm in [False,True]:
    for clip in ["positive","centered"]:
        d=H.copy()
        zs=[W["fc1_w"]]+[W[f"conv{i}_w"].sum(axis=(2,3)) for i in [6,5]]
        z=W["conv4_w"].sum(axis=(2,3))
        r=np.zeros((96,96))
        for g in range(4): r[g*24:(g+1)*24,g*24:(g+1)*24]=z[g*24:(g+1)*24]
        zs += [r+np.eye(96),W["conv3_w"].sum(axis=(2,3)),W["conv2_w"].sum(axis=(2,3))]
        for z in zs:
            d=np.maximum(d,0)
            if norm: z=z/(np.linalg.norm(z,axis=1,keepdims=True)+1e-12)
            d=d@z
            if clip=="centered": d-=d.mean(axis=1,keepdims=True)
            d/=np.linalg.norm(d,axis=1,keepdims=True)+1e-12
        print("\nnorm/clip",norm,clip)
        print("descriptor projections\n",d@desc)
        for u in range(8):
            print(u,"top",np.argsort(d[u])[-8:][::-1],"bottom",np.argsort(d[u])[:5])
        print("RGB",d@rgb)
        np.save(f"/work/backproject_{norm}_{clip}.npy",d)
