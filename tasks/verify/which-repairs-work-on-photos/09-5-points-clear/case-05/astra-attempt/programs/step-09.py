# WHY: Compare edit subspaces and approximate inter-family linear relations using weight tensors only.
import numpy as np
z=np.load('/work/head_analysis.npz')
A1,A2,D1,D2=[z[k] for k in ['A1','A2','D1','D2']]
f=np.load('/work/families.npz')
np.set_printoptions(precision=5,suppress=True,linewidth=180)
for layer in [1,2]:
    Ds=[f[f'F{x}{layer}'] for x in ['A','B','C']]
    svds=[np.linalg.svd(d,full_matrices=False) for d in Ds]
    print("\nLAYER",layer)
    for a,b in [(0,1),(0,2),(1,2)]:
        print("pair","ABC"[a],"ABC"[b])
        for r in [1,2,3,4,8,12]:
            ua,sa,va=svds[a]; ub,sb,vb=svds[b]
            left=np.linalg.svd(ua[:,:r].T@ub[:,:r],compute_uv=False)
            right=np.linalg.svd(va[:r]@vb[:r].T,compute_uv=False)
            print("rank",r,"left",left,"right",right)
        ua,sa,va=svds[a]; ub,sb,vb=svds[b]
        for r in [2,4,12]:
            print("fraction",r,"B in A-left",np.linalg.norm(ua[:,:r].T@Ds[b])/np.linalg.norm(Ds[b]),
                  "B in A-right",np.linalg.norm(Ds[b]@va[:r].T)/np.linalg.norm(Ds[b]))
# Check relationships of first-layer edit directions to the healthy backbone's final convolution weights.
K=W['conv6_w'].reshape(128,-1)
print("\nBackbone-weight Gram weighted first-layer edit norms")
for j in range(10):
    d=D1[j][:,:-1]
    print(j, np.linalg.norm(d@K), "raw",np.linalg.norm(d),
          "bias-direction product norm",np.linalg.norm(d@W['conv6_b']))
