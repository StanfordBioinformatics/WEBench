# WHY: Inspect spatial/color structure and weight correlations; no inputs or network evaluations are used.
import numpy as np
z = np.load("/work/source_weights.npz")
w = z["conv1_w"]
np.set_printoptions(precision=3, suppress=True, linewidth=160)
for i in range(32):
    mat = w[i].reshape(3,15)
    u,s,v = np.linalg.svd(mat,full_matrices=False)
    print("\nfilter",i,"color singular values",s,"dominant color",u[:,0])
    print("channel-sum kernel:\n",w[i].sum(axis=0))
    print("dominant spatial kernel:\n",(s[0]*v[0]).reshape(3,5))
print("\nHorizontal weight autocorrelations:")
for shift in range(1,5):
    print(shift, np.sum(w[:,:,:,shift:]*w[:,:,:,:-shift]) /
          np.sqrt(np.sum(w[:,:,:,shift:]**2)*np.sum(w[:,:,:,:-shift]**2)))
print("conv2 input-channel norms", np.linalg.norm(z["conv2_w"].transpose(1,0,2,3).reshape(32,-1),axis=1))
