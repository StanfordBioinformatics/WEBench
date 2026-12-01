# WHY: Inspect the supplied weights and biases without evaluating the network at any input.
import numpy as np
print(type(W))
print(list(W.keys()))
for k in range(1,8):
    a=np.asarray(W[f"W{k}"]); b=np.asarray(W[f"b{k}"])
    print("layer",k,"shape",a.shape,"nonzeros",np.count_nonzero(a),
          "range",(a.min(),a.max()),"bias range",(b.min(),b.max()))
    print("row nonzeros",np.count_nonzero(a,axis=1))
    print("bias",b)
np.savez("/work/source_weights.npz",**{key:np.asarray(W[key]) for key in W})
