# WHY: Finalize the selected weight-only design and verify its arrays. Prepare
# procedural inputs solely for a post-selection numerical smoke test.
import numpy as np, shutil, hashlib, sys
sys.path.insert(0,"/work")
from tensor_objective import TensorObjective
shutil.copyfile("/work/joint_best12.npz","/work/answer.npz")
ans=dict(np.load("/work/answer.npz"))
shapes={"conv6_w":(12,128,7,1),"conv6_b":(12,),
        "fc1_w":(128,12),"fc1_b":(128,)}
assert set(ans)==set(shapes)
for k,v in ans.items():
    assert v.shape==shapes[k] and v.dtype==np.float64
    assert np.isfinite(v).all() and np.max(np.abs(v))<=1e6
    print(k,v.shape,str(v.dtype),"max_abs",float(np.max(np.abs(v))))
d=dict(np.load("/work/joint_tensor_data.npz"))
obj=TensorObjective(d)
info=obj(np.load("/work/joint_tensor_best.npy"),details=True)
source_total=float(d["linear_norm"]+d["source_norms"].sum())
residual=float(info["linear"]+d["source_norms"].sum()+info["terms"].sum())
print("relative pooled weight-tensor squared residual",residual/source_total)
print("relative linear weight-tensor squared residual",float(info["linear"]/d["linear_norm"]))
print("sha256",hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())
# No network evaluations occur here.
yy,xx=np.meshgrid(np.linspace(-1,1,64),np.linspace(-1,1,64),indexing="ij")
images=np.zeros((4,3,64,64),dtype=np.float32)
images[1]=np.stack([2*xx,2*yy,xx+yy])
images[2]=np.stack([np.sin(3*np.pi*xx),np.cos(2*np.pi*yy),np.sin(np.pi*(xx+yy))])
rng=np.random.default_rng(17)
images[3]=rng.uniform(-2,2,size=(3,64,64)).astype(np.float32)
np.save("/work/smoke_inputs.npy",images)
