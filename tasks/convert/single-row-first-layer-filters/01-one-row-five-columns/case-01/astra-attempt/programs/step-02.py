# WHY: Examine kernel symmetries, colour structure, and downstream weight importance; no network is run.
import numpy as np
d=np.load("/work/source_weights.npz")
w=d["conv1_w"]
v=d["conv2_w"]
np.set_printoptions(precision=3,suppress=True,linewidth=140)
luma=w.sum(axis=1)
for i in range(32):
    dc=w[i].sum(axis=(1,2))
    sym=(w[i,:,0]+w[i,:,2])/2
    asym=(w[i,:,2]-w[i,:,0])/2
    print(f"\n{i}: colour DC {dc}; vertical-odd energy fraction {2*np.sum(asym**2)/np.sum(w[i]**2):.3f}; conv2 norm {np.linalg.norm(v[:,i]):.3f}")
    print(luma[i])
print("\nconv2 channel norms",np.sqrt(np.sum(v*v,axis=(0,2,3))))
print("\nconv1 colour aggregate Gram")
print(np.einsum("ocuv,oduv->cd",w,w))
print("\nconv1 row aggregate Gram")
print(np.einsum("ocuv,ocwv->uw",w,w))
