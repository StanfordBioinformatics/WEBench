# WHY: Identify algebraic repair mechanisms and exact shared components through matrix comparisons.
import numpy as np
D=np.load("/work/head_analysis.npz")
A,B,dA,dB=[D[k] for k in ("A","B","dA","dB")]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
one=np.r_[np.ones(128)/np.sqrt(128),0.]
print("source fc1 mean std",np.std(A[:,:128].mean(1)))
for j in [0,1,2,3,4,5,6,7,8,9]:
    u,s,vt=np.linalg.svd(dA[j],full_matrices=False)
    v=vt[0]
    if v@one<0: v=-v; u[:,0]*=-1
    left=u[:,0]*s[0]
    av=A@v
    print("\ncand",j,"s0",s[0],"right one cos",v@one,"right bias",v[-1],
          "left vs A v cos",left@av/np.linalg.norm(left)/np.linalg.norm(av),
          "left/A v coefficient",left@av/(av@av),
          "left residual",np.linalg.norm(left-(left@av/(av@av))*av))
    print("v min/max/std",v.min(),v.max(),v.std(),"fc1 bias change norm",np.linalg.norm(dA[j][:,-1]))
    print("projection formula residual",np.linalg.norm(dA[j]+np.outer(A@v,v)))
print("\nscalar relations:")
for j,k in [(0,3),(8,3),(0,8),(6,1),(5,9),(2,4),(7,2)]:
    for name,ds in [("fc1",dA),("fc2_weight",dB[:,:,:128]),("fc2",dB)]:
        scale=np.vdot(ds[j],ds[k])/np.vdot(ds[k],ds[k])
        res=ds[j]-scale*ds[k]
        print(j,k,name,"scale",scale,"residual norm",np.linalg.norm(res),"residual rank sv",np.linalg.svd(res,compute_uv=False)[:4])
print("\ndB2-dB7 row norms",np.linalg.norm(dB[2]-dB[7],axis=1))
print("dB6-scaled dB1:")
scale=np.vdot(dA[6],dA[1])/np.vdot(dA[1],dA[1])
r=dB[6]-scale*dB[1]
print("scale",scale,"residual row norms",np.linalg.norm(r,axis=1),"residual bias",r[:,-1])
print("source B row means",B[:,:128].mean(1))
print("dB9 singular vectors")
u,s,vt=np.linalg.svd(dB[9],full_matrices=False)
print("s",s,"U",u[:,:2],"v mean/std/bias",[(x[:128].mean(),x[:128].std(),x[-1]) for x in vt[:2]])
