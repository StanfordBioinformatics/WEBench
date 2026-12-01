# WHY: Audit the final arrays and create independent synthetic inputs for a post-selection numerical sanity check.
import numpy as np, hashlib, json
from scipy.ndimage import gaussian_filter
from scipy.special import ndtr
a=np.load("/work/answer.npz")
expected={"conv6_w":(20,128,7,1),"conv6_b":(20,),"fc1_w":(128,20),"fc1_b":(128,)}
assert set(a.files)==set(expected)
for name,shape in expected.items():
    v=a[name]
    assert v.shape==shape and v.dtype==np.float64
    assert np.isfinite(v).all() and np.max(np.abs(v))<=1e6
    print(name,"shape",v.shape,"max_abs",float(np.max(np.abs(v))),"norm",float(np.linalg.norm(v)))
d=np.load("/work/tensor_basis.npz")
selection=np.load("/work/pool_selection.npz")
run=int(selection["best"]);z=np.load(f"/work/poolfactor_{run}.npz")
K=np.load("/work/folded.npz")["K"]
source_linear=np.asarray(W["fc1_w"])@(ndtr(d["beta"]/d["gamma"])[:,None]*K)
candidate_linear=a["fc1_w"]@(ndtr(z["t"])[:,None]*a["conv6_w"].reshape(20,-1))
relative=np.linalg.norm(candidate_linear-source_linear)/np.linalg.norm(source_linear)
objective=float(z["objective"]);total=float(selection["omega"]@selection["consts"])
digest=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
print("selected run",run,"relative pooled tensor objective",objective/total)
print("unweighted first-order physical weight-product relative Frobenius error",relative)
print("frozen SHA256",digest)
with open("/work/final_audit.json","w") as out:
    json.dump({"sha256":digest,"selected_run":run,"tensor_objective":objective,
               "relative_tensor_objective":objective/total,
               "first_order_weight_relative_error":float(relative)},out,indent=2)
rng=np.random.default_rng(61073)
images=np.zeros((8,3,64,64),dtype=np.float32)
images[1]=np.array([-.8,.2,.7],dtype=np.float32)[:,None,None]
images[2]=rng.uniform(-1.5,1.5,size=(3,64,64))
for i,sigma in [(3,1.0),(4,3.0),(5,8.0)]:
    u=rng.normal(size=(3,64,64))
    u=gaussian_filter(u,sigma=(0,sigma,sigma))
    u=u/(u.std()+1e-12)*.65
    images[i]=np.clip(u,-2,2)
yy,xx=np.mgrid[:64,:64]
images[6]=np.stack([np.sin(xx/5),np.sin(yy/7),np.cos((xx+yy)/9)]).astype(np.float32)
base=np.zeros((3,64,64))
for scale in [1.,2.,4.,8.]:
    u=gaussian_filter(rng.normal(size=(3,64,64)),sigma=(0,scale,scale))
    base+=u/(u.std()+1e-12)
images[7]=np.clip(base/base.std()*.75,-2,2)
np.save("/work/sanity_inputs.npy",images)
print("synthetic diagnostic input file",images.shape,images.min(),images.max())
