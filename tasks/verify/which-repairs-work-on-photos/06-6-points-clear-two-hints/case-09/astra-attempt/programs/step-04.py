# WHY: Distinguish correction strength and row-mean changes from unrelated weight changes; no network evaluation.
import numpy as np
np.set_printoptions(precision=5, suppress=True, linewidth=180)
A1=np.column_stack([W["fc1_w"],W["fc1_b"]])
A2=np.column_stack([W["fc2_w"],W["fc2_b"]])
D1=[W[f"cand{j}_U1"]@W[f"cand{j}_V1"].T for j in range(10)]
D2=[W[f"cand{j}_U2"]@W[f"cand{j}_V2"].T for j in range(10)]
means=np.array([d[:,:128].mean(1) for d in D1])
print("fc1 mean-step cosines\n",(means@means.T)/np.outer(np.linalg.norm(means,axis=1),np.linalg.norm(means,axis=1)))
left=[]; right=[]
for d in D1:
    u,s,v=np.linalg.svd(d,full_matrices=False)
    sign=1 if v[0,:128].sum()>0 else -1
    left.append(sign*u[:,0]); right.append(sign*v[0])
print("fc1 leading left-vector cosines\n",np.array(left)@np.array(left).T)
print("fc1 leading right-vector cosines\n",np.array(right)@np.array(right).T)
for name,Ds in [("D1",D1),("D2",D2)]:
    print(name,"candidate 1/2.7 versus 5 residual singular values")
    print(np.linalg.svd(Ds[1]/2.7-Ds[5],compute_uv=False)[:25])
    print(name,"candidate 9 vs 2 right/left subspace overlaps")
    u9,s9,v9=np.linalg.svd(Ds[9],full_matrices=False)
    for j in [0,1,2,3,5,6,7,8]:
        uj,sj,vj=np.linalg.svd(Ds[j],full_matrices=False)
        rank=min(12,np.count_nonzero(sj>1e-8))
        print(j,"left fraction",np.linalg.norm(uj[:,:rank].T@Ds[9])/np.linalg.norm(Ds[9]),
              "right fraction",np.linalg.norm(Ds[9]@vj[:rank].T)/np.linalg.norm(Ds[9]))
print("\nOutput bias-only differences 4 - 2",D2[4][:,-1]-D2[2][:,-1])
for j in [0,1,2,3,4,5,6,7,8,9]:
    B1=A1+D1[j]; B2=A2+D2[j]
    relm=B2[:,:128].mean(1)
    relm-=relm.mean()
    print("cand",j,"fc2 centered-across-classes row means",relm,
          "bias spread", np.std(B2[:,-1]))
