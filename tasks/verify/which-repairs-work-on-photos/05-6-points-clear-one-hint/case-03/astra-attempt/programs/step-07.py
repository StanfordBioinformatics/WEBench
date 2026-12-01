# WHY: Compare class-discriminative weight geometry and quantify exact rowwise attenuation or bias damage.
import numpy as np
z=np.load("/work/head_analysis.npz"); A=[z["A1"],z["A2"]]; D=[z["D1"],z["D2"]]
R=[D[k]+A[k] for k in range(2)]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print("candidate7 update versus candidate5, per output row: scale, weight residual, excess bias")
for c in range(12):
    a=D[1][5,c,:128]; b=D[1][7,c,:128]
    s=b@a/(a@a)
    print(c, s, np.linalg.norm(b-s*a), D[1][7,c,128]-s*D[1][5,c,128])
C=np.eye(12)-np.ones((12,12))/12
groups=[[0,1,3,11],[2,6,8,10],[4,5,7,9]]
Q=np.zeros((12,12))
for g in groups:
    Q[np.ix_(g,g)]=np.eye(4)-np.ones((4,4))/4
target=np.isin(np.arange(12),[0,7,8]).astype(float); target-=target.mean(); target/=np.linalg.norm(target)
print("\nhead: class-contrast fc2 norm, within-group fc2 norm, fc2 mean contrast norm, linear product norm, constant-direction product norm, target alignment")
for j in [-1]+list(range(10)):
    a,b=A if j<0 else (R[0][j],R[1][j])
    b=C@b
    prod=b[:,:128]@a[:,:128]
    const=prod.mean(axis=1)*np.sqrt(128)
    print(j, np.round([np.linalg.norm(b),np.linalg.norm(Q@b),
                       np.sqrt(128)*np.linalg.norm(b[:,:128].mean(axis=1)),
                       np.linalg.norm(prod),np.linalg.norm(const),target@const],5))
print("\nWithin-group centered row distances, output weights")
for j in [-1]+list(range(10)):
    b=A[1] if j<0 else R[1][j]
    vals=[]
    for g in groups:
        bg=b[g,:128]
        vals.append(np.linalg.norm(bg-bg.mean(axis=0)))
    print(j,np.round(vals,5))
