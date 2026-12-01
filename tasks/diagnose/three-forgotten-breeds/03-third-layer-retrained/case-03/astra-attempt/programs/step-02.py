# WHY: Compute weight-only class-path alignments and conv3 spectral diagnostics.
import numpy as np
w = np.load("/work/weights.npz")
names = ["Bulldog","PitBull","Birman","Boxer","BritShort","Chihuahua","EgyptMau",
         "Pointer","Havanese","Keeshond","Leonberger","MaineCoon","MinPin","Persian","Pom","Pug"]
A = w["conv3_w"].reshape(96,-1)
B4 = np.zeros((96,96))
for g in range(4):
    B4[g*24:(g+1)*24,g*24:(g+1)*24] = w["conv4_w"][g*24:(g+1)*24].sum((2,3))
B5 = w["conv5_w"].sum((2,3))
B6 = w["conv6_w"].sum((2,3))
F1,F2 = w["fc1_w"],w["fc2_w"]
u,s,vt = np.linalg.svd(A, full_matrices=False)
print("conv3 singular values:",np.round(s,3))
print("conv3 row norms:",np.round(np.linalg.norm(A,axis=1),3))
print("class head norms and bias")
for j,n in enumerate(names):
    print(j,n,round(np.linalg.norm(F2[j]),3),round(float(w["fc2_b"][j]),3))
paths={}
for gate in [0.25,0.5,1.]:
    paths[f"signed{gate}"] = (F2-F2.mean(0)) @ F1 @ B6 @ B5 @ (np.eye(96)+gate*B4)
for mix in [0.,0.25,0.5,1.]:
    def pos(M): return np.maximum(M,0)+mix*np.minimum(M,0)
    paths[f"positive{mix}"] = (F2-F2.mean(0)) @ pos(F1) @ pos(B6) @ pos(B5) @ (np.eye(96)+0.5*pos(B4))
print("Per path: conv3 bias alignment, mean alignment, normalized A-projection, leading singular alignment")
for key,D in paths.items():
    D = D/(np.linalg.norm(D,axis=1,keepdims=True)+1e-20)
    metrics=np.stack([D@w["conv3_b"], D@A.mean(1), np.linalg.norm(D@A,axis=1),
                      D@u[:,0], np.sum((D@u[:,:5])**2,axis=1)],1)
    print(key)
    print(np.round(metrics,3))
np.savez("/work/algebra.npz",B4=B4,B5=B5,B6=B6,u=u,s=s,vt=vt,**paths)
