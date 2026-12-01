# WHY: Verify group-specific edit scaling and quantify layer coupling using weight products, not network activations.
import numpy as np
D=np.load("/work/head_analysis.npz")
A,B,dA,dB=[D[k] for k in ("A","B","dA","dB")]
np.set_printoptions(precision=6,suppress=True,linewidth=180)
groups=[[0,1,3,10],[2,4,7,9],[5,6,8,11]]
merged={0,2,6}
m=B[:,:128].mean(1); global_mean=m.mean()
pred_mean=np.array([(1.5 if i in merged else .25)*(global_mean-m[i]) for i in range(12)])
observed=dB[9][:,:128].mean(1)
print("candidate9 row-mean correction ratios",observed/pred_mean)
pred_bias=np.zeros(12)
for g in groups:
    bg=B[g,-1].mean()
    for i in g:
        pred_bias[i]=.5*(bg-B[i,-1]) + (-.0625 if i in merged else .1875)
print("candidate9 bias correction ratios",dB[9][:,-1]/pred_bias)
for j in [0,3,8]:
    b=B+dB[j]
    bc=b[:,:128]-b[:,:128].mean(0)
    u,s,v=np.linalg.svd(dA[j],full_matrices=False)
    left=u[:,0]
    projected=bc@left
    print("\ncandidate",j,"fc1 dominant left norm",s[0])
    print("output-weight coupling vector",projected)
    print("coupling norm",np.linalg.norm(projected),
          "unconditional coordinatewise upper bound",
          np.linalg.norm(np.abs(bc)@np.abs(left)))
    print("centered fused fc1-edit norm",np.linalg.norm(bc@dA[j]),
          "centered fused fc2-edit norm",
          np.linalg.norm((dB[j][:,:128]-dB[j][:,:128].mean(0))@A))
print("\npairwise final-head distances")
for j,k in [(0,3),(0,8),(3,8),(5,9)]:
    C=lambda x: x-x.mean(0)
    print(j,k,"A",np.linalg.norm(dA[j]-dA[k]),
          "B",np.linalg.norm(C(dB[j]-dB[k])))
