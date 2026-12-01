# WHY: Compare weight tensors along directions derived solely from other weights.
import numpy as np
D=np.load("/work/source_weights.npz")
A=D["fc2_w"]; F=D["fc1_w"]; b=D["fc1_b"]
m=F.mean(1)
print("fc2 means sorted by fc1 incoming-weight mean:")
for lo,hi in [(0,32),(32,64),(64,96),(96,128),(0,64),(64,128),(112,128)]:
    ix=np.argsort(m)[lo:hi]
    print(lo,hi,"fc1 mean range",np.round([m[ix].min(),m[ix].max()],5))
    print(np.round(A[:,ix].mean(1),5))
print("Correlation of each fc2 row with fc1 row mean:")
print(np.round(np.corrcoef(np.vstack([A,m]))[:12,12],5))
print("fc2 times fc1 (row norm, mean, max, min):")
P=A@F
for j in range(12):
    print(j,np.round([np.linalg.norm(P[j]),P[j].mean(),P[j].max(),P[j].min()],5))
print("fc1 mean by fc2 argmax label:")
for j in range(12):
    ix=np.argmax(A,axis=0)==j
    print(j,ix.sum(),np.round([m[ix].mean(),np.linalg.norm(F[ix],axis=1).mean()] if ix.any() else [],5))
print("fc2 row means on columns with fc1 mean above thresholds:")
for t in [-.02,-.01,0,.005,.01,.015,.02]:
    ix=m>t
    print(t,ix.sum(),np.round(A[:,ix].mean(1),5))
