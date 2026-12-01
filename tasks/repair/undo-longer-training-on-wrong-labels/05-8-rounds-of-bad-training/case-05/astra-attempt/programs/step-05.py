# WHY: Separate corruption-aligned weight directions from retained within-group class contrasts.
import numpy as np
D=np.load("/work/head_source.npz")
A,b,C,d=[D[k] for k in ("A","b","C","d")]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
Q=[]
names=[]
for ii,r,name in [([4,7,8],10,"small_dogs"),([2,3,9],11,"cats")]:
    q=np.zeros(12); q[ii]=-1/3; q[r]=1
    Q.append(q); names.append(name+"_receiver_vs_missing")
    for j in range(2):
        q=np.zeros(12); q[ii[j]]=1; q[ii[2]]=-1
        Q.append(q); names.append(name+"_missing_contrast"+str(j))
q=np.zeros(12);q[[4,7,8,10]]=1/4;q[[2,3,9,11]]=-1/4
Q.append(q);names.append("dog_vs_cat")
q=np.zeros(12);q[[0,1,5,6]]=1/4;q[[2,3,4,7,8,9,10,11]]=-1/8
Q.append(q);names.append("unaffected_vs_groups")
Q=np.array(Q); Z=Q@C
print("Contrasts",names)
print("Weight norms",np.linalg.norm(Z,axis=1))
print("Weight means",Z.mean(1))
print("Normalized Gram\n",np.corrcoef(Z))
print("Cross-layer norms",np.linalg.norm(Z@A,axis=1))
print("Cross-layer coordinate-mean projections",(Z@A).mean(1))
print("C projection onto top fc1 subspaces:")
U,s,V=np.linalg.svd(A,full_matrices=False)
for n in [6,8,12,16,24,32]:
    print(n,np.sum((C@U[:,:n])**2,axis=1)/np.sum(C*C,axis=1))
missing=[2,3,4,7,8,9]; kept=[0,1,5,6]
p=C[missing]
print("Missing across-row maxima quantiles",np.quantile(p.max(0),[0,.1,.25,.5,.75,.9,1]))
print("Missing across-row means quantiles",np.quantile(p.mean(0),[0,.1,.25,.5,.75,.9,1]))
print("All columns: k, mean A, missing mean/max/min, unchanged mean/max, receiver mean")
for k in range(128):
    print(k, np.round([A[k].mean(),p[:,k].mean(),p[:,k].max(),p[:,k].min(),
                       C[kept,k].mean(),C[kept,k].max(),C[[10,11],k].mean()],4))
