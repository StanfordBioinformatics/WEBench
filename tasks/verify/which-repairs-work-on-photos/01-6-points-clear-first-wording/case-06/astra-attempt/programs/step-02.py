# WHY: Compare candidate edits algebraically, separating shared repair directions from additional damage.
import numpy as np
z=np.load("/work/heads.npz"); A1=z["A1"]; A2=z["A2"]; D1=z["D1"]; D2=z["D2"]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
for k,D in enumerate([D1,D2],1):
    F=D.reshape(10,-1); N=np.linalg.norm(F,axis=1)
    print("\nLayer",k,"edit cosines:\n",(F@F.T)/(N[:,None]*N))
    print("pairwise differences:\n",np.linalg.norm(F[:,None]-F[None,:],axis=2))
    print("bias fraction:",np.linalg.norm(D[:,:,-1],axis=1)/N)
for j in [1,3,4,5,7,9]:
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    print("\nCand",j,"rank-one details")
    print("V bias",v[0,-1],"U mean/std",u[:,0].mean(),u[:,0].std())
    print("U abs top:",sorted(enumerate(u[:,0]),key=lambda p:abs(p[1]),reverse=True)[:10])
    print("V abs top:",sorted(enumerate(v[0]),key=lambda p:abs(p[1]),reverse=True)[:10])
    print("Source projection along U: norm / cosine to V",np.linalg.norm(u[:,0]@A1), (u[:,0]@A1)@v[0]/np.linalg.norm(u[:,0]@A1))
    print("Source projection along V: norm / cosine to U",np.linalg.norm(A1@v[0]),u[:,0]@(A1@v[0])/np.linalg.norm(A1@v[0]))
print("\nfc1 source singular values:",np.linalg.svd(A1,compute_uv=False)[:15])
for j in range(10):
    print(j,"fc1 top singulars",np.linalg.svd(A1+D1[j],compute_uv=False)[:6])
for a,b in [(2,8),(0,6),(7,9),(4,9),(1,5)]:
    print("\nComparison",a,b)
    for k,D in enumerate([D1,D2],1):
        t=np.vdot(D[b],D[a])/np.vdot(D[b],D[b])
        R=D[a]-t*D[b]
        print("layer",k,"scale",t,"resid norm",np.linalg.norm(R),"resid SVs",np.linalg.svd(R,compute_uv=False)[:8])
        if k==2:
            print("resid row norms",np.linalg.norm(R,axis=1))
            print("bias difference",D[a,:,-1]-D[b,:,-1])
