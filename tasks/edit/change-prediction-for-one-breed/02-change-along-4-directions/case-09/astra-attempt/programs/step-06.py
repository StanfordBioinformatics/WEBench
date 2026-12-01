# WHY: Prepare fixed, label-independent augmentations for EXECUTE-based mean/covariance measurements.
import numpy as np
X=np.load("/work/all_images.npy")
variants=[X[:,:,:,::-1].copy()]
for dy,dx in ((4,4),(-4,-4)):
    P=np.pad(X,((0,0),(0,0),(4,4),(4,4)),mode="edge")
    variants.append(P[:,:,4+dy:68+dy,4+dx:68+dx].copy())
Y=np.concatenate(variants)
np.save("/work/augmented_images.npy",Y)
for k in range(9):
    np.save(f"/work/aug_batch_{k}.npy",Y[k*12:(k+1)*12])
A=np.load("/work/fc1_w.npy"); b=np.load("/work/fc1_b.npy")
C=np.load("/work/fc2_w.npy")
print("Globally inactive rows on nonnegative g:",
      np.where((A.max(axis=1)<=0)&(b<=0))[0])
M=np.load("/work/source_measurements.npz")
hm=M["H"].mean(0)
print("Low-activity rows (source measurements only):")
for j in np.argsort(hm)[:24]:
    print(int(j),"mean h",round(hm[j],4),"max h",round(M["H"][:,j].max(),4),
          "fc2",np.round(C[:,j],4),"row norm",round(np.linalg.norm(A[j]),3))
