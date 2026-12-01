# WHY: Compute pair contrasts and descriptive filter statistics via fixed weight transformations, not network evaluation.
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=180)
v = W["fc2_w"] - W["fc2_w"].mean(axis=0,keepdims=True)
a = v@W["fc1_w"]
pairs=[(0,6),(1,2),(3,5),(4,7)]
d=np.array([a[i]-a[j] for i,j in pairs])
print("Pair contrast cosine",pairs)
print(d@d.T/np.outer(np.linalg.norm(d,axis=1),np.linalg.norm(d,axis=1)))
print("Head singular values",np.linalg.svd(a,compute_uv=False))
u,s,vt=np.linalg.svd(a,full_matrices=False)
print("Head label coordinates:",u[:,:5]*s[:5])

k=W["conv1_w"]
dc=k.sum(axis=(2,3))
lum=k.sum(axis=1)/np.sqrt(3)
yy,xx=np.mgrid[-1:2,-2:3]
features=np.column_stack([
    dc.sum(axis=1)/np.sqrt(3),
    (dc[:,0]-dc[:,1])/np.sqrt(2),
    (dc[:,2]-(dc[:,0]+dc[:,1])/2)/np.sqrt(1.5),
    np.linalg.norm(lum.reshape(32,-1),axis=1),
    np.abs((lum*xx).sum(axis=(1,2))),
    np.abs((lum*yy).sum(axis=(1,2))),
    W["conv1_b"]
])
features=(features-features.mean(axis=0))/np.maximum(features.std(axis=0),1e-9)
print("Descriptor columns: luminance DC, R-G DC, B-yellow DC, luminance norm, horizontal moment, vertical moment, bias")
for method in ["signed","positive","positive_centered","energy"]:
    z=v.copy()
    for l in [0,6,5,4,3,2]:
        k=W["fc1_w"] if l==0 else W[f"conv{l}_w"]
        if method=="signed":
            t=k if l==0 else k.sum(axis=(2,3))
        elif method.startswith("positive"):
            t=np.maximum(k,0)
            if l!=0: t=t.sum(axis=(2,3))
        else:
            t=k*k
            if l!=0: t=t.sum(axis=(2,3))
        if l==4:
            q=np.zeros((96,96))
            for g in range(4):
                q[g*24:(g+1)*24,g*24:(g+1)*24]=t[g*24:(g+1)*24]
            t=q+np.eye(96)
        t=t/np.maximum(np.linalg.norm(t,axis=1,keepdims=True),1e-9)
        if method=="positive_centered":
            t=t-t.mean(axis=0,keepdims=True)
        z=z@t
    z=z/np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1e-9)
    print(method, "first-conv descriptors:")
    print(z@features)
    np.save(f"/work/conv1_path_{method}.npy",z)
print("First-conv filter DC and biases")
print(np.column_stack([np.arange(32),dc,W["conv1_b"]]))
