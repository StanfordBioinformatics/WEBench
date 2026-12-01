# WHY: Inspect weight-derived common-mode directions, their positivity, and head projections onto them.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
z=np.load("/work/heads.npz"); b=np.load("/work/bases.npz")
A1=z["A1"]; A2=z["A2"]; D1=z["D1"]; D2=z["D2"]
for name in ["B","S","Q"]:
    print("\nBASE",name)
    for layer in [1,2]:
        D=b[f"{name}{layer}"]
        u,s,v=np.linalg.svd(D,full_matrices=False)
        if v[0,-1]<0:
            v[0]*=-1;u[:,0]*=-1
        print("layer",layer,"singulars",s[:6])
        print("top right: bias",v[0,-1],"min,max",v[0,:128].min(),v[0,:128].max(),
              "sum",v[0,:128].sum(),"negative energy",np.linalg.norm(np.minimum(v[0,:128],0)))
        print("top left",u[:,0] if layer==2 else u[:20,0])
        if layer==2:
            print("source projection along this weight direction",A2@v[0])
            print("source in edit left space",u[:,:3].T@A2@v[:3].T)
            print("source rowspace fraction",np.linalg.norm(D@np.linalg.pinv(A2)@A2)/np.linalg.norm(D))
# Compare the last-layer coefficients on the same orthonormal directions from B2.
ub,sb,vb=np.linalg.svd(b["B2"],full_matrices=False)
if vb[0,-1]<0: vb[0]*=-1; ub[:,0]*=-1
print("\nFinal head projections on B2 leading direction")
for j in [-1,0,1,2,3,4,5,6,7,8,9]:
    E=A2 if j<0 else A2+D2[j]
    print(j,E@vb[0])
# Exact row support in each first-layer edit and each second-layer edit.
print("\nUnchanged first-layer rows")
for name in ["B","S","Q"]:
    print(name,np.flatnonzero(np.linalg.norm(b[name+"1"],axis=1)<1e-10))
    print("Unchanged second-layer input columns",np.flatnonzero(np.linalg.norm(b[name+"2"],axis=0)<1e-10))
