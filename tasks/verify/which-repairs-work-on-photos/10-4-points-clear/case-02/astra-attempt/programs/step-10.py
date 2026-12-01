# WHY: Compare output-layer edits along weight-derived singular directions, without constructing inputs.
import numpy as np
Z=np.load("/work/weight_analysis.npz")
A1,A2,D1,D2=(Z[k] for k in ("A1","A2","D1","D2"))
np.set_printoptions(precision=4,suppress=True,linewidth=170)
SVD={}
for j in [0,1,2,6,8,9]:
    u,s,v=np.linalg.svd(D2[j],full_matrices=False)
    if v[0,:128].sum()<0:
        v[0]*=-1;u[:,0]*=-1
    SVD[j]=(u,s,v)
    print("D2",j,"top singulars",s[:4])
    print("leading right stats",v[0,:128].min(),v[0,:128].max(),
          "cos constant",v[0,:128].sum()/np.sqrt(128),
          "bias",v[0,-1],"negative count",sum(v[0,:128]<0))
    print("leading left",u[:,0])
inds=[0,1,2,6,8,9]
print("right singular direction cosines\n",np.array([[SVD[j][2][0]@SVD[k][2][0] for k in inds] for j in inds]))
print("left singular direction cosines\n",np.array([[SVD[j][0][:,0]@SVD[k][0][:,0] for k in inds] for j in inds]))
T2=1.25*D2[8]
for k in [6,8,9]:
    v=SVD[k][2][0]
    print("\nProjected edit discrepancies along D2",k,"right singular direction")
    for j in range(10):
        E=(D2[j]-T2)@v
        E-=E.mean()
        print(j,np.linalg.norm(E),np.round(E,3))
