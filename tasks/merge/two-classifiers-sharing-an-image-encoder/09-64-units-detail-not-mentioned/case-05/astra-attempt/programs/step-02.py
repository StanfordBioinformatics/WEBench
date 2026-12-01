# WHY: Identify provably linear ReLUs on g >= 0 and measure the rank of their combined affine map.
import numpy as np
D=np.load("/work/source_weights.npz")
linear_maps=[]
for p in ["A","B"]:
    U=D[p+"_fc1_w"]; b=D[p+"_fc1_b"]; V=D[p+"_fc2_w"]
    positive=(U>=0).all(1)
    linear=positive & (b>=0)
    dead=(U<=0).all(1)&(b<=0)
    nonlinear=~(linear|dead)
    print(p,"nonnegative rows",positive.sum(),"provably linear",linear.sum(),"dead",dead.sum(),"remaining",nonlinear.sum())
    print("nonnegative-row bias range",b[positive].min(),b[positive].max())
    print("remaining indices",np.where(nonlinear)[0])
    print("remaining biases",b[nonlinear])
    print("positive rows with negative bias",np.where(positive & (b<0))[0])
    M=V[:,linear]@U[linear]
    C=V[:,linear]@b[linear]+D[p+"_fc2_b"]
    M=M-M.mean(0)
    C=C-C.mean()
    linear_maps.append(M)
    print("linear-map singular values",np.linalg.svd(M,compute_uv=False))
M=np.concatenate(linear_maps)
print("combined centered linear-map singular values",np.linalg.svd(M,compute_uv=False))
for name in ["trunk_conv6_b","trunk_attn_q"]:
    print(name,D[name])
