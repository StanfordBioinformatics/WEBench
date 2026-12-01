# WHY: Recover exact scaling, bias offsets, and row mixing from weight matrices alone.
import numpy as np
np.set_printoptions(precision=6,suppress=True,linewidth=180)
A=np.column_stack((W["fc1_w"],W["fc1_b"]))
B=np.column_stack((W["fc2_w"],W["fc2_b"]))
D1=[W[f"cand{j}_U1"]@W[f"cand{j}_V1"].T for j in range(10)]
D2=[W[f"cand{j}_U2"]@W[f"cand{j}_V2"].T for j in range(10)]
for a,b in [(3,0),(6,0),(1,7),(9,5),(4,5)]:
    print("\nScale",a,"relative to",b)
    for label,ds in [("fc1",D1),("fc2",D2)]:
        x,y=ds[a][:,:128],ds[b][:,:128]
        scale=np.sum(x*y)/np.sum(y*y)
        print(label,"global scale",scale,"residual",np.linalg.norm(x-scale*y))
        if label=="fc2":
            scales=np.sum(x*y,1)/np.sum(y*y,1)
            print("row scales",scales)
            print("row residuals",np.linalg.norm(x-scales[:,None]*y,axis=1))
            print("bias residual",ds[a][:,128]-scales*ds[b][:,128])
print("\nCandidate 8 relative to reconstructed candidate 5 before bias offsets")
base=B+D2[5]
base[[0,5,9,11],128]+=.225
diff=B+D2[8]-base
for r in np.where(np.linalg.norm(diff,axis=1)>1e-8)[0]:
    options=[]
    for s in range(12):
        if s==r: continue
        v=base[s]-base[r]
        t=diff[r]@v/(v@v)
        options.append((np.linalg.norm(diff[r]-t*v),s,t))
    print("row",r,"best mixture fits",sorted(options)[:2])
print("\nfc1 top components")
for j in [0,1,4,6,7,8]:
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    print("candidate",j)
    for k in range(2):
        print(k,"s",s[k],"right mean-direction cosine",abs(v[k,:128].sum()/np.sqrt(128)),
              "right bias",v[k,128],
              "right quantiles",np.quantile(v[k,:128],[0,.1,.5,.9,1]),
              "left cosine to source mean",np.dot(u[:,k],A[:,:128].mean(1))/np.linalg.norm(A[:,:128].mean(1)))
print("\nPairwise fc1 mean-step cosines:")
M=np.array([d[:,:128].mean(1) for d in D1])
print(M@M.T/(np.linalg.norm(M,axis=1)[:,None]*np.linalg.norm(M,axis=1)[None,:]))
print("\nRow data: index source_fc1_mean; cand0,1,4,6,7,8 steps; source_fc2_column_norm")
for i in range(128):
    print(i, *[round(x,6) for x in [A[i,:128].mean(),*[M[j,i] for j in [0,1,4,6,7,8]],np.linalg.norm(B[:,i]-B[:,i].mean())]])
