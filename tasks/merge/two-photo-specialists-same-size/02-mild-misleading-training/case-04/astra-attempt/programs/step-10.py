# WHY: Compute affine weight products and cancellation metrics, not activations, to assess safe fc1 compression.
import numpy as np
M=np.load("/work/structural_masks.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=180)
for p in ["A","B"]:
    c=W[p+"_conv6_w"].reshape(128,-1); cb=W[p+"_conv6_b"]
    f=W[p+"_fc1_w"]; fb=W[p+"_fc1_b"]
    labs=M[p+"_conv6_cluster"]
    on=np.flatnonzero((labs==0)|(labs==3))
    oth=np.flatnonzero(labs==2)
    fold=f[:,on]@c[on]
    b=fb+f[:,on]@cb[on]
    n=np.linalg.norm(fold,axis=1)
    vn=np.linalg.norm(f[:,oth],axis=1)
    # Cancellation of carrier kernels is another weight-only stability indicator.
    outnorm=np.linalg.norm(W[p+"_fc2_w"]-W[p+"_fc2_w"].mean(0),axis=0)
    residual=M[p+"_fc1_residual"]
    print(p,"fc1 rows: bias after affine folding, folded kernel norm, other-input norm, output norm")
    print(np.round(np.column_stack([np.arange(128),b,n,vn,outnorm]),3))
    print("residual thresholds/counts",[(t,int((residual>t).sum())) for t in [.4,.45,.48,.5,.52,.55]])
    print("fc2 max-abs thresholds/counts",[(t,int((np.max(np.abs(W[p+'_fc2_w']),axis=0)>t).sum())) for t in [.09,.10,.11,.12,.13,.14]])
