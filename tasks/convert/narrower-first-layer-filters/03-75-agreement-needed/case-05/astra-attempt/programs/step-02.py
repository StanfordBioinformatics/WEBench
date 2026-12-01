# WHY: Analyze only supplied filters and downstream weight norms to characterize the kernel-compression problem.
import numpy as np
z=np.load("/work/source_weights.npz")
w=z["conv1_w"]
v=z["conv2_w"]
basis=np.array([[1,1,1],[1,0,-1],[1,-2,1]],float)
basis/=np.linalg.norm(basis,axis=1,keepdims=True)
wc=np.einsum("kc,ocuv->okuv",basis,w)
print("Color-basis energies [luminance, red-blue, green-opponent]:",np.sum(wc**2,axis=(0,2,3)))
print("conv2 input-channel norms:",np.round(np.sqrt(np.sum(v*v,axis=(0,2,3))),3))
print("Filter structure, luminance weights and color energy fractions:")
for i in range(32):
    print(i,"color fractions",np.round(np.sum(wc[i]**2,axis=(1,2))/np.sum(wc[i]**2),3))
    print(np.round(wc[i,0],3))
print("conv2 spatial energy")
print(np.round(np.sum(v*v,axis=(0,1)),3))
print("First layer spatial covariance, summed over filters and channels")
m=w.reshape(96,15)
e=np.linalg.eigvalsh(m.T@m)
print("eigenvalues",np.round(e,5))
