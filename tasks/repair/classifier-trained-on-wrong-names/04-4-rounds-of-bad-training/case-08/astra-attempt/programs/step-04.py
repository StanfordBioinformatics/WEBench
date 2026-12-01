# WHY: Separate class, group, and relabel contrasts in weight space; inspect cross-layer alignment to guide an analytic repair.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A=W["fc1_w"]; a=W["fc1_b"]; B=W["fc2_w"]; b=W["fc2_b"]
groups=[[0,5,6,9],[1,2,7,10],[3,4,8,11]]; targets=[5,10,8]
H=np.stack([B[g].mean(0) for g in groups]); H-=H.mean(0)
D=np.stack([B[t]-B[[j for j in g if j!=t]].mean(0) for g,t in zip(groups,targets)])
E=[]
for g,t in zip(groups,targets):
    er=[j for j in g if j!=t]
    E.extend([(B[er[0]]-B[er[1]])/np.sqrt(2),
              (B[er[0]]+B[er[1]]-2*B[er[2]])/np.sqrt(6)])
E=np.array(E)
print("group-centered H gram",H@H.T)
print("D H^T",D@H.T)
print("E H^T",E@H.T)
print("E gram",E@E.T)
print("D E^T",D@E.T)
print("H A norm",np.linalg.norm(H@A,axis=1))
print("D A gram",(D@A)@(D@A).T)
print("E A gram",(E@A)@(E@A).T)
print("D A H^T A^T",(D@A)@(H@A).T)
print("E A H^T A^T",(E@A)@(H@A).T)
# Orthonormal class-space basis: group contrasts, target/source contrasts, source/source contrasts.
q=[]
q.append((np.array([int(j in groups[0])-int(j in groups[1]) for j in range(12)]))/np.sqrt(8))
q.append((np.array([int(j in groups[0])+int(j in groups[1])-2*int(j in groups[2]) for j in range(12)]))/np.sqrt(24))
for g,t in zip(groups,targets):
    r=np.zeros(12);r[g]=-1/np.sqrt(12);r[t]=3/np.sqrt(12);q.append(r)
for g,t in zip(groups,targets):
    er=[j for j in g if j!=t]
    r=np.zeros(12);r[er[0]]=1/np.sqrt(2);r[er[1]]=-1/np.sqrt(2);q.append(r)
    r=np.zeros(12);r[er[0]]=1/np.sqrt(6);r[er[1]]=1/np.sqrt(6);r[er[2]]=-2/np.sqrt(6);q.append(r)
Q=np.array(q); C=Q@B
print("basis B norms",np.linalg.norm(C,axis=1))
print("basis B A norms",np.linalg.norm(C@A,axis=1))
print("basis Amean alignment",(C@A).mean(1))
print("basis Bmean alignment",C.mean(1))
print("basis B bias alignment",C@a)
print("basis output bias",Q@b)
for name, direction in [("ones",np.ones(128)),("conv6norm",np.linalg.norm(W["conv6_w"].reshape(128,-1),axis=1)),("conv6bias",W["conv6_b"])]:
    direction=direction/np.linalg.norm(direction)
    print(name,"C A direction",C@A@direction)
np.savez("/work/head_geometry.npz",Q=Q,H=H,D=D,E=E)
