# WHY: Convert the selected algebraic factors into the required weights, validate identities and schema locally, and prepare independent synthetic sanity inputs.
import numpy as np, hashlib, json
from scipy.ndimage import gaussian_filter
S=np.load("/work/balanced_setup.npz")
T=np.load("/work/robust_best.npz")
P=np.linalg.solve(S["U"].T,T["V"].T).T
mapping=P/S["gam"][None,:]
C=mapping@S["A"]
cb=mapping@(S["b"]-S["bet"])+T["t"]
B=T["B"]
db=S["d"]+S["F"]@S["mu"]-B@T["mut"]
answer={
    "conv6_w":C.reshape(20,128,7,1).astype(np.float64),
    "conv6_b":cb.astype(np.float64),
    "fc1_w":B.astype(np.float64),
    "fc1_b":db.astype(np.float64)
}
for key,a in answer.items():
    assert np.isfinite(a).all() and np.max(np.abs(a))<=1e6
    print(key,a.shape,a.dtype,"maxabs",float(np.max(np.abs(a))))
np.savez("/work/answer.npz",**answer)
digest=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
print("answer SHA256",digest)
print("Embedding reconstruction relative residual",
      np.linalg.norm(P@S["U"]-T["V"])/np.linalg.norm(T["V"]))
print("Selected weight-tensor objective",float(T["loss"]))
print("Tensor residual components",T["losses"])
# These are generated images only, not hidden activations or network calculations.
rng=np.random.default_rng(47391)
yy,xx=np.mgrid[-1:1:64j,-1:1:64j]
images=np.zeros((4,3,64,64),dtype=np.float32)
images[1]=np.stack([xx,yy,.5*(xx+yy)])
noise=rng.normal(size=(3,64,64))
noise=gaussian_filter(noise,sigma=(0,2.5,2.5))
noise=noise/np.sqrt(np.mean(noise**2))
images[2]=np.clip(.6*noise,-2,2)
ellipse=np.exp(-3*(xx**2+1.8*yy**2))
texture=.15*np.sin(17*xx+7*yy)+.12*np.cos(11*yy-4*xx)
images[3]=np.stack([1.2*ellipse-.6+texture,
                   .7*ellipse-.4+texture,
                   .3*ellipse-.3+texture])
assert np.isfinite(images).all() and np.max(np.abs(images))<=100
np.save("/work/sanity_inputs.npy",images)
json.dump({"sha256":digest,"weight_objective":float(T["loss"]),
           "selection":"weight tensors only; frozen before EXECUTE"},
          open("/work/design_record.json","w"))
