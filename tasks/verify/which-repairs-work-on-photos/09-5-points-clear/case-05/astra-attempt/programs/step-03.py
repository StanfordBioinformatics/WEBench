# WHY: Decompose candidate weight edits and compare class structure without computing network activations.
import numpy as np
z=np.load('/work/head_analysis.npz')
A1,A2,D1,D2=[z[k] for k in ['A1','A2','D1','D2']]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print("mislabels\n",W['mislabel_matrix'])
print("source fc1 bias",A1[:,-1])
print("source fc2 bias",A2[:,-1])
print("source fc2 row weight norms",np.linalg.norm(A2[:,:-1],axis=1))
for j in range(10):
    print("\nCAND",j)
    print("fc1 sv",np.linalg.svd(D1[j],compute_uv=False)[:13])
    print("fc2 sv",np.linalg.svd(D2[j],compute_uv=False))
    print("fc1 edit weights/bias",np.linalg.norm(D1[j][:,:-1]),np.linalg.norm(D1[j][:,-1]))
    print("fc2 edit weights/bias",np.linalg.norm(D2[j][:,:-1]),np.linalg.norm(D2[j][:,-1]))
    print("fc2 repaired bias",A2[:,-1]+D2[j][:,-1])
    print("fc2 repaired row norms",np.linalg.norm((A2+D2[j])[:,:-1],axis=1))
    if np.linalg.matrix_rank(D1[j],tol=1e-6)==1:
        u,s,v=np.linalg.svd(D1[j],full_matrices=False)
        print("rank1 fc1 right weight/bias norms",np.linalg.norm(v[0,:-1]),v[0,-1])
        print("rank1 fc1 right min max mean std",v[0,:-1].min(),v[0,:-1].max(),v[0,:-1].mean(),v[0,:-1].std())
for j,k in [(0,4),(0,6),(2,9),(3,5),(7,8),(5,7)]:
    print("\nPAIR",j,k)
    for ds in [D1,D2]:
        scale=np.vdot(ds[j],ds[k])/np.vdot(ds[j],ds[j])
        resid=ds[k]-scale*ds[j]
        print("scale",scale,"resid norm",np.linalg.norm(resid),"sv",np.linalg.svd(resid,compute_uv=False)[:12])
