# WHY: Measure breed-to-breed consistency of the proposed contrast using weight inner products only.
import numpy as np
D = np.load("/work/weight_analysis.npz")
A, b = D["A"], D["b"]
names = ["Abyssinian","Bengal","Birman","Bombay","Egyptian Mau","Maine Coon","Persian","Ragdoll","Russian Blue","Siamese",
         "Beagle","English Cocker Spaniel","English Setter","German Shorthaired Pointer","Great Pyrenees","Havanese",
         "Miniature Pinscher","Pug","Samoyed","Yorkshire Terrier"]
C = A-A.mean(axis=0)
m = A[:10].mean(axis=0)-A[10:].mean(axis=0)
s = np.r_[np.ones(10), -np.ones(10)]
within = A-np.repeat(np.stack([A[:10].mean(axis=0), A[10:].mean(axis=0)]), 10, axis=0)
np.set_printoptions(precision=4, suppress=True, linewidth=180)
print("Breed: centered norm, weight-alignment margin, cosine with signed species direction")
for i in range(20):
    print(f"{names[i]:28} {np.linalg.norm(C[i]):.4f} {(C[i]@m)*s[i]:.4f} {(C[i]@m)*s[i]/np.linalg.norm(C[i])/np.linalg.norm(m):.4f}")
print("Within-breed-contrast singular values:", np.linalg.svd(within, compute_uv=False))
print("Mean contrast norm:", np.linalg.norm(m))
print("Average centered weight norm, by group:", np.linalg.norm(C[:10],axis=1).mean(),np.linalg.norm(C[10:],axis=1).mean())
print("Mean squared centered weight norm, by group:", np.mean(C[:10]**2)*128,np.mean(C[10:]**2)*128)
print("fc2 column mean range:", A.mean(axis=0).min(), A.mean(axis=0).max())
print("fc2 row-mean and group-row-mean:", A.mean(axis=1),m.mean())
print("Head Gram matrix:")
print(C @ C.T)
