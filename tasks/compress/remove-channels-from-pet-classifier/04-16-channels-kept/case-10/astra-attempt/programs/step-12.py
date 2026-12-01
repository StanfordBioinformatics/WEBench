# WHY: Convert the selected weight-space factors into the required convolution and fc1 arrays, with analytic BN-based bias correction.
import sys, json, hashlib
import numpy as np
from scipy.special import ndtr
from scipy.ndimage import gaussian_filter
sys.path.insert(0,"/work")
import tensor_compress_pooled as tc
d=np.load("/work/tensor_source.npz")
x=np.load("/work/tensor_best_pooled.npz")["x"]
_,_,B,Cw,t=tc.unpack(x)
R=np.linalg.solve(d["U"].T,B.T).T
C=d["invroot"]@Cw
gamma=d["gamma"]; beta=d["beta"]
conv=R@(d["A"]/gamma[:,None])
bias=R@((d["b"]-beta)/gamma)+t
mu_source=np.exp(-0.5*(beta/gamma)**2)/np.sqrt(2*np.pi)+(beta/gamma)*ndtr(beta/gamma)
mu_new=np.exp(-0.5*t*t)/np.sqrt(2*np.pi)+t*ndtr(t)
fc_bias=d["f"]+(d["F"]*gamma)@mu_source-C@mu_new
# Positive homogeneity balances the two adjacent weight tensors exactly.
scale=np.sqrt(np.linalg.norm(C,axis=0)/np.linalg.norm(conv,axis=1))
answer={
    "conv6_w":np.asarray((conv*scale[:,None]).reshape(16,128,7,1),dtype=np.float64),
    "conv6_b":np.asarray(bias*scale,dtype=np.float64),
    "fc1_w":np.asarray(C/scale[None,:],dtype=np.float64),
    "fc1_b":np.asarray(fc_bias,dtype=np.float64),
}
for name,a in answer.items():
    assert np.all(np.isfinite(a)) and np.max(np.abs(a))<=1e6
    print(name,a.shape,a.dtype,"range",(a.min(),a.max()),"norm",np.linalg.norm(a))
print("coordinate reconstruction residual",np.linalg.norm(R@d["U"]-B))
print("mixing coefficient row norms",np.linalg.norm(R,axis=1))
np.savez("/work/answer.npz",**answer)
sha=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
loss,parts,_=tc.objective(x,True)
manifest={"sha256":sha,"tensor_objective":float(loss),
          "tensor_residual_fraction":float(parts.sum()/np.dot(tc.const,tc.order_weights)),
          "channels":16,"selected_using":"weights only; no EXECUTE results"}
open("/work/frozen_design.json","w").write(json.dumps(manifest,indent=2))
print("frozen design",manifest)
# Fixed procedural inputs are for EXECUTE-only sanity checks, never for fitting or selection.
rng=np.random.default_rng(4916)
images=np.zeros((8,3,64,64),dtype=np.float32)
images[1]=0.7
images[2]=-0.7
images[3]=np.array([0.7,-0.2,-0.6],dtype=np.float32)[:,None,None]
images[4]=rng.uniform(-2,2,size=(3,64,64))
for j,sigma in [(5,1.5),(6,4.0),(7,9.0)]:
    im=gaussian_filter(rng.normal(size=(3,64,64)),sigma=(0,sigma,sigma))
    im=im/(im.std()+1e-12)*0.8
    images[j]=np.clip(im,-2,2)
np.save("/work/sanity_inputs.npy",images)
