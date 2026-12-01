# WHY: Analyze singular vectors and class-projected conv2 coefficients using weight algebra only.
import numpy as np
z=np.load("/work/weights.npz")
p=np.load("/work/channel_paths.npz")
C=z["conv2_w"]
F2=z["fc2_w"]
print("Head class: bias, row norm, positive norm, sum")
for j in range(16):
    print(j,*np.round([z["fc2_b"][j],np.linalg.norm(F2[j]),np.linalg.norm(np.maximum(F2[j],0)),F2[j].sum()],4))
M=C.reshape(64,-1)
u,s,v=np.linalg.svd(M,full_matrices=False)
print("conv2 singular values",np.round(s,3))
print("conv2 DC singular values",np.round(np.linalg.svd(C.sum((2,3)),compute_uv=False),3))
for name in ["signed_contrast","rectified"]:
    A=p[name].copy()
    A/=np.linalg.norm(A,axis=1,keepdims=True)
    print("\n",name,"class: bias, projmean, projnorm, DCnorm, DCmin, DCmax, leading SV fractions")
    B=A@M
    D=A@C.sum((2,3))
    for j in range(16):
        print(j,*np.round([A[j]@z["conv2_b"],B[j].mean(),np.linalg.norm(B[j]),
                          np.linalg.norm(D[j]),D[j].min(),D[j].max()],3),
              np.round((A[j]@u[:,:5])**2,3))
    print("DC class coefficient rows")
    print(np.round(D,2))
print("Conv1 norms, DC RGB, bias")
for i in range(32):
    print(i,round(np.linalg.norm(z["conv1_w"][i]),3),np.round(z["conv1_w"][i].sum((1,2)),3),
          round(z["conv1_b"][i],3), "conv2 incoming mean",round(C[:,i].mean(),4))
