# WHY: Analyze head directions and hidden-unit weight associations; no inputs or network activations are computed.
import numpy as np
z = np.load("/work/source_weights.npz")
w, b = z["fc2_w"], z["fc2_b"]
names = ["Abyssinian","Birman","Bombay","EgyptianMau","Ragdoll","RussianBlue","AmBulldog","PitBull","Boxer","Havanese","JapaneseChin","Keeshond","Leonberger","MinPinscher","Newfoundland","Pomeranian","Pug","Samoyed","StaffBull","Yorkshire"]
c=w-w.mean(0)
u,s,v=np.linalg.svd(c,full_matrices=False)
np.set_printoptions(precision=3,suppress=True,linewidth=160)
print("Centered row norms:",np.linalg.norm(c,axis=1))
print("Row sums:", c.sum(1))
print("fc1 incoming row norms:",np.linalg.norm(z["fc1_w"],axis=1))
print("Head directions, signed breed loadings:")
for k in range(8):
    ids=np.argsort(u[:,k])
    print(k, "singular value",round(float(s[k]),3),
          "negative",[(names[i],round(float(u[i,k]*s[k]),3)) for i in ids[:5]],
          "positive",[(names[i],round(float(u[i,k]*s[k]),3)) for i in ids[-5:][::-1]])
print("Strongest head columns and their breed associations:")
for j in np.argsort(-np.linalg.norm(c,axis=0))[:40]:
    ids=np.argsort(c[:,j])
    print(int(j),"incoming norm",round(float(np.linalg.norm(z["fc1_w"][j])),3),
          "positive",[(names[i],round(float(c[i,j]),3)) for i in ids[-4:][::-1]],
          "negative",[(names[i],round(float(c[i,j]),3)) for i in ids[:3]])
print("Centered head Gram matrix:")
print(c@c.T)
