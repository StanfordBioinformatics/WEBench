# WHY: Compare semantic coat-color contrasts with a weight-only linear path contraction.
import numpy as np
A=np.asarray(W["fc2_w"]); F=np.asarray(W["fc1_w"])
K1=np.asarray(W["conv1_w"]).sum((2,3))
K2=np.asarray(W["conv2_w"]).sum((2,3))
K3=np.asarray(W["conv3_w"]).sum((2,3))
K4=np.zeros((96,96))
R4=np.asarray(W["conv4_w"]).sum((2,3))
for g in range(4):
    K4[g*24:(g+1)*24,g*24:(g+1)*24]=R4[g*24:(g+1)*24]
K5=np.asarray(W["conv5_w"]).sum((2,3))
K6=np.asarray(W["conv6_w"]).sum((2,3))
T=F@K6@K5@(np.eye(96)+K4)@K3@K2@K1
C=A-A.mean(0)
names=["Aby","Bir","Bom","Mau","Coon","Per","Rag","Blue","Bulldog","Pit",
       "Basset","Beagle","Boxer","Kees","Leo","MinPin","Newf","Pug","Sam","Staff"]
print("Ungated RGB path coefficients (not activations):")
P=C@T
for n,p in zip(names,P):
    print(n,np.round(p,5))
warm=T@np.array([1.,0.,-1.])
warm-=warm.mean()
print("Contrast alignment with ungated R-minus-B path:")
for i,j in [(0,7),(14,13),(15,16),(3,7),(4,5),(0,3)]:
    d=C[i]-C[j]
    print(names[i]+"-"+names[j], float(d@warm/np.linalg.norm(d)/np.linalg.norm(warm)))
print("Raw head Gram for cat and warm-dog directions:")
idx=[0,3,4,5,7,13,14,15,16]
print(np.round((C@C.T)[np.ix_(idx,idx)],4))
np.savez("/work/weight_geometry.npz", rgb_path=T, centered_head=C)
