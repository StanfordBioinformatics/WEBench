# WHY: Weight-only analysis of first-layer DC response, spatial moments, and folded-normalisation structure.
import numpy as np
D=np.load("/work/source_arrays.npz")
K=D["conv1_w"]; b=D["conv1_b"]
s=K.sum(axis=(2,3))
np.set_printoptions(precision=5,suppress=True)
print("Channel sums per first-layer filter:\n",s)
print("Biases:",b)
for ridge in [0., .1, 1.]:
    A=np.column_stack([s,np.ones(32)])
    penalty=np.diag([ridge,ridge,ridge,0.])
    v=np.linalg.solve(A.T@A+penalty,A.T@(-b))
    residual=A@v+b
    print("ridge",ridge,"estimated standardized mean, negative common beta:",v,
          "residual RMS",np.sqrt(np.mean(residual**2)))
print("DC singular values:",np.linalg.svd(s,compute_uv=False))
print("Color Gram matrix:",np.einsum("ochw,odhw->cd",K,K))
print("Average spatial weight power:\n",np.mean(K*K,axis=(0,1)))
print("Camera singular values:",np.linalg.svd(D["cam_gain"][0]*D["cam_mix"],compute_uv=False))
print("Blur variance:",np.sum(D["cam_blur"]*np.arange(-5,6)**2))
for ax in [2,3]:
    print("neighbor correlation, axis",ax,
          np.sum(np.take(K,range(K.shape[ax]-1),axis=ax)*np.take(K,range(1,K.shape[ax]),axis=ax))/np.sum(K*K))
