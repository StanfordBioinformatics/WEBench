# WHY: Decompose supplied kernels into row-even/row-odd, colour, and first-moment components; no network is evaluated.
import numpy as np
D=np.load("/work/source_weights.npz")
w=D["conv1_w"]
v2=D["conv2_w"]
x=np.arange(-2,3,dtype=float)
y=np.arange(-1,2,dtype=float)
gray=w.sum(axis=1)
gx=np.einsum("oyx,x->o",gray,x)
gy=np.einsum("oyx,y->o",gray,y)
dc=gray.sum(axis=(1,2))
gn=np.linalg.norm(gray,axis=(1,2))
odd=(w[:,:,2,:]-w[:,:,0,:])/np.sqrt(2)
even=(w[:,:,2,:]+w[:,:,0,:]-2*w[:,:,1,:])/np.sqrt(6)
strength=np.sqrt(np.sum(v2*v2,axis=(0,2,3)))
print("filter | gray norm | DC | dx | dy | vertical-odd fraction | vertical-even fraction | conv2-column norm")
for k in range(32):
    den=np.linalg.norm(w[k])
    print(f"{k:2d}  {gn[k]:7.3f} {dc[k]:7.3f} {gx[k]:8.3f} {gy[k]:8.3f}",
          f"{np.linalg.norm(odd[k])/den:7.3f} {np.linalg.norm(even[k])/den:7.3f} {strength[k]:7.3f}")
for k in (8,9,10,11,14,18,20,21,22,24,28,31):
    print("gray filter",k,":\n",np.round(gray[k],3))
print("Conv1 output-channel covariance eigenvalues:",np.round(np.linalg.eigvalsh(w.reshape(32,-1)@w.reshape(32,-1).T),4))
