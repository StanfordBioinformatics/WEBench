# WHY: Decompose head weights into known relabelling contrasts and measure cross-layer weight alignment, without evaluating a network.
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
z=np.load("/work/original.npz")
A=z["fc1_w"]; a=z["fc1_b"]; B=z["fc2_w"]; b=z["fc2_b"]
groups=[[0,1,3,11],[2,4,8,10],[5,6,7,9]]
targets=[3,2,5]; neg=[0,1,4,6,7,8,9,10,11]
u,s,v=np.linalg.svd(A,full_matrices=False)
meanN=B[neg].mean(0); meanT=B[targets].mean(0)
directions={"ones":np.ones(128)/np.sqrt(128),"negative_mean":meanN/np.linalg.norm(meanN),"target_mean":meanT/np.linalg.norm(meanT)}
for i,g in enumerate(groups):
    d=B[g].mean(0); directions["group"+str(i)]=d/np.linalg.norm(d)
for name,d in directions.items():
    print(name, "normAprojection",np.linalg.norm(d@A), "A rowmean projection",np.mean(d@A), "top U dot",d@u[:,:15])
print("row means A, min/max/std",np.min(A.mean(1)),np.max(A.mean(1)),np.std(A.mean(1)))
print("A row norm range",np.percentile(np.linalg.norm(A,axis=1),[0,10,25,50,75,90,100]))
print("B hidden col norm range",np.percentile(np.linalg.norm(B,axis=0),[0,10,25,50,75,90,100]))
print("correlation across hidden units:\nlabels: meanN,meanT,Amean,Anorm,bias,Bnorm")
print(np.corrcoef(np.array([meanN,meanT,A.mean(1),np.linalg.norm(A,axis=1),a,np.linalg.norm(B,axis=0)])))
print("projected B energies top A left modes",np.linalg.norm(B@u[:,:20],axis=0))
print("B centered top A left modes",np.linalg.norm((B-B.mean(0))@u[:,:20],axis=0))
Bc=B-B.mean(1,keepdims=True)
print("row-mean-centered B Gram:\n",Bc@Bc.T)
D=np.array([B[g].mean(0) for g in groups])
print("group means Gram",D@D.T)
within=B.copy()
for g in groups: within[g]-=B[g].mean(0)
print("within-group B singular",np.linalg.svd(within,compute_uv=False))
print("within-group row-mean-centered B singular",np.linalg.svd(within-within.mean(1,keepdims=True),compute_uv=False))
print("A col mean correlation with conv6 bias",np.corrcoef(A.mean(0),z["conv6_b"])[0,1])
print("A col norm correlation with conv6 norm",np.corrcoef(np.linalg.norm(A,axis=0),np.linalg.norm(z["conv6_w"].reshape(128,-1),axis=1))[0,1])
print("B positive fractions",np.mean(B>0,axis=1))
print("A*B per-class norms",np.linalg.norm(Bc@A,axis=1))
print("A*B per-class cosine")
C=Bc@A
print(C@C.T/np.outer(np.linalg.norm(C,axis=1),np.linalg.norm(C,axis=1)))
