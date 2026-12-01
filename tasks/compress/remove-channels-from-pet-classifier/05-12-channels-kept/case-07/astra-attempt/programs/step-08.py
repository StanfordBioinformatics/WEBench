# WHY: Write the chosen weight-only compression and verify its coefficient identities.
import numpy as np
D=np.load("/work/source_weights.npz")
Z=np.load("/work/linear_analysis.npz")
R=np.load("/work/refinement_analysis.npz")
U=R["U"]
A=D["fc1_w"]
F=Z["F"]
alpha=Z["alpha"]
mean=Z["mean"]

# relu(y) is replaced analytically by mean + alpha*(y - bn6_beta).
# Project only the centered, variable component onto the retained output subspace.
B=U.T@(A*alpha)
K=B@F
center=B@(Z["b"]-D["bn6_beta"])
scale=np.linalg.norm(K,axis=1)
offset=np.full(12,64.0,dtype=np.float64)

conv_w=(K/scale[:,None]).reshape(12,128,7,1)
conv_b=center/scale+offset
fc_w=U*scale[None,:]
fc_b=D["fc1_b"]+A@mean-fc_w@offset

ans=dict(conv6_w=conv_w,conv6_b=conv_b,fc1_w=fc_w,fc1_b=fc_b)
for name,a in ans.items():
    a=np.asarray(a,dtype=np.float64)
    assert np.all(np.isfinite(a)) and np.max(np.abs(a))<=1e6
    ans[name]=a
    print(name,a.shape,a.dtype,"max magnitude",np.max(np.abs(a)))
np.savez("/work/answer.npz",**ans)

expected_w=U@(U.T@Z["M"])
expected_b=D["fc1_b"]+A@mean+U@center
print("linear coefficient identity error",
      np.max(np.abs(fc_w@conv_w.reshape(12,-1)-expected_w)))
print("constant coefficient identity error",
      np.max(np.abs(fc_w@conv_b+fc_b-expected_b)))
print("folded BN-centering coefficients",np.round(center/scale,5))

# Synthetic inputs for numerical sanity only; no weight selection or fitting will use them.
rng=np.random.default_rng(6012)
yy,xx=np.mgrid[0:64,0:64]/63
images=[np.zeros((3,64,64)),np.full((3,64,64),-1.0),np.full((3,64,64),1.0)]
images.append(np.stack([2*xx-1,2*yy-1,xx-yy]))
for j in range(4):
    z=np.zeros((3,64,64))
    for f in range(1,8):
        phase=rng.uniform(0,2*np.pi,size=(3,1,1))
        angle=rng.uniform(0,2*np.pi)
        z+=rng.normal(size=(3,1,1))*np.sin(
            2*np.pi*f*(np.cos(angle)*xx+np.sin(angle)*yy)+phase)/f
    z=np.clip(z, -2, 2)
    images.append(z)
np.save("/work/sanity_inputs.npy",np.asarray(images,dtype=np.float32))
