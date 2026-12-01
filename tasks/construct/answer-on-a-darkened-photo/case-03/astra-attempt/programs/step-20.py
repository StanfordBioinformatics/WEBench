# WHY: Bound arithmetic magnitudes over the entire input domain and freeze the artifact;
# these are interval bounds, not evaluations at particular inputs.
import numpy as np, hashlib, json
p="/work/answer.npz"; z=np.load(p)
bound=np.full(3,100.)
bounds={}
for layer in ["c1","c2","c3","c4"]:
    w=np.abs(z[layer+"_w"].astype(np.float64))
    b=np.abs(z[layer+"_b"])
    bound=b+np.einsum("oihw,i->o",w,bound)
    bound*=1.0001  # conservative allowance for float32 accumulation
    bounds[layer]=float(bound.max())
flat=np.repeat(bound,64)
hidden=(np.abs(z["f1_w"])@flat+np.abs(z["f1_b"]))*1.0001
output=(np.abs(z["f2_w"])@hidden+np.abs(z["f2_b"]))*1.0001
bounds["f1"]=float(hidden.max()); bounds["f2"]=float(output.max())
digest=hashlib.sha256(open(p,"rb").read()).hexdigest()
print("full-box absolute upper bounds:",bounds)
print("float32 maximum:",float(np.finfo(np.float32).max))
print("SHA256:",digest)
np.savez("/work/domain_bounds.npz",**{k:np.array(v) for k,v in bounds.items()})
json.dump({"sha256":digest,"bounds":bounds,"weights_frozen_before_execute":True},
          open("/work/frozen_manifest.json","w"),indent=2)
# Synthetic diagnostics only; none is a photograph or used for fitting.
y,x=np.mgrid[0:64,0:64]
gray=np.broadcast_to(np.linspace(-2,2,64)[None,None,:],(3,64,64)).copy()
pattern=np.stack([1.3*np.sin(x/9)+.3*np.cos(y/7),
                  1.1*np.sin(x/9+.3)+.3*np.cos(y/8),
                  .9*np.sin(x/9+.6)+.4*np.cos(y/8)],axis=0)
stress=np.stack([100*((x+y)%2*2-1),100*(x%2*2-1),100*(y%2*2-1)]).astype(float)
inputs=np.stack([np.zeros((3,64,64)),np.full((3,64,64),-2.),
                 np.full((3,64,64),2.),gray,pattern,stress]).astype(np.float64)
np.save("/work/frozen_diagnostics.npy",inputs)
