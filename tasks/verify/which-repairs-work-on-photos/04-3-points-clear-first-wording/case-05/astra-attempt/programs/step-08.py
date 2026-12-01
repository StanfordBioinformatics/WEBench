# WHY: Measure head-weight imbalance along weight-derived directions, without applying any network to an input.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
z=np.load("/work/heads.npz"); f=np.load("/work/families.npz")
A,B,D1,D2,H1,H2=[z[k] for k in ["A","B","D1","D2","H1","H2"]]
groups=[[0,1,3,4],[7,2,8,10],[5,6,9,11]]
heads=[("source",A,B)]+[(str(i),H1[i],H2[i]) for i in range(10)]
heads += [(s,A+f[s+"1"],B+f[s+"2"]) for s in ["C","F","G"]]
for label,a,b in heads:
    # Filter norms and row sums are weight statistics, not measured activations.
    n=np.linalg.norm(a[:,:-1],axis=1)
    m=a[:,:-1].mean(axis=1)
    norm_loading=b[:,:-1]@n
    mean_loading=b[:,:-1]@m
    print(label, "norm loading centered",norm_loading-norm_loading.mean())
    print(" sink-minus-victims norm loading",
          [norm_loading[g[0]]-norm_loading[g[1:]].mean() for g in groups])
    print(" sink-minus-victims mean loading",
          [mean_loading[g[0]]-mean_loading[g[1:]].mean() for g in groups])
    print("A row-norm mean/std",n.mean(),n.std(),
          "A mean-vector norm",np.linalg.norm(m))
print("Trunk last-layer weight norms and bias statistics:")
for k in ["conv5_w","conv5_b","conv6_w","conv6_b","attn_q"]:
    v=W[k]
    print(k,"norm",np.linalg.norm(v),"range",v.min(),v.max(),"mean/std",v.mean(),v.std())
