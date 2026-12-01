# WHY: Analyze sparse edit components, shared patterns, and head-weight alignments only.
import numpy as np
F, A, b1 = W["fc2_w"], W["fc1_w"], W["fc1_b"]
cs = [14,11,2,13,1,3,17,16,12,19]
Fc = F-F.mean(axis=0)
summaries = np.array([np.ones(128), A.sum(axis=1), b1,
                     np.linalg.norm(A,axis=1),np.linalg.norm(F,axis=0)])
for j,c in enumerate(cs):
    E = W[f"edit{j}_dw"]
    print("\nEDIT",j,"TARGET",c)
    for r in np.flatnonzero(np.linalg.norm(E,axis=1)>0):
        v=E[r]
        large=np.abs(v)>.004
        small=~large
        print("ROW",r,"large_count",large.sum(),"large_entries",
              [(int(k),round(v[k],4)) for k in np.flatnonzero(large)])
        print("small_minmax/mean/std",v[small].min(),v[small].max(),v[small].mean(),v[small].std())
        print("dot[ones,fc1_sum,fc1_bias,fc1_norm,fc2_norm]",np.round(summaries@v,5))
        print("dot[F_target,F_row,F_target+,F_row+,center_target,center_row]",
              np.round([v@F[c],v@F[r],v@np.maximum(F[c],0),
                        v@np.maximum(F[r],0),v@Fc[c],v@Fc[r]],5))
        print("large_small_targetdot",v[large]@F[c,large],v[small]@F[c,small])
        print("small corr with fc2 rows",np.round((F[:,small]@v[small])/
              (np.linalg.norm(F[:,small],axis=1)*np.linalg.norm(v[small])),3))
