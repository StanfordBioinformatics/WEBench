# WHY: Finish the weights-only decomposition, write the required four-array answer, and freeze it before any execution diagnostics.
import sys,json,hashlib
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
sys.path.insert(0,"/work")
from scale_robust_compression import setup_scale_objective
W=dict(np.load("/work/source_weights.npz")); setup=np.load("/work/compression_setup.npz")
obj=setup_scale_objective(W,setup)
x=np.load("/work/scale_best_state.npz")["x"]
r=minimize(obj.fun,x,jac=True,method="L-BFGS-B",
           bounds=[(None,None)]*2560+[(-.7,8.)]*20,
           options={"maxiter":1200,"ftol":2e-13,"gtol":2e-6,"maxcor":40,"maxls":30})
loss,P,t,D,m,stats=obj.fun(r.x,True)
obj.candidate(r.x,"/work/answer.npz")
np.savez("/work/final_tensor_state.npz",x=r.x)
A=np.load("/work/answer.npz")
expected={"conv6_w":(20,128,7,1),"conv6_b":(20,),"fc1_w":(128,20),"fc1_b":(128,)}
assert set(A.files)==set(expected)
for name,shape in expected.items():
    a=A[name]
    assert a.shape==shape and a.dtype==np.float64
    assert np.isfinite(a).all() and np.max(np.abs(a))<=1e6
    print(name,shape,str(a.dtype),"max_abs",float(np.max(np.abs(a))))
digest=hashlib.sha256(Path("/work/answer.npz").read_bytes()).hexdigest()
report=dict(design="20-channel multi-metric, multi-scale algebraic weight-tensor decomposition",
            tensor_degrees=list(range(1,25)),objective=float(loss),
            objective_normalizer=float(obj.const),relative_tensor_residual=float(loss/obj.const),
            shifts=t.tolist(),sha256=digest,execute_used_for_design=False,
            unchanged_layers="layers 1-5 and fc2 supplied by grader",
            uncertainty="No natural-photograph accuracy measurement is available.")
Path("/work/final_design.json").write_text(json.dumps(report,indent=2))
print("final tensor objective",float(loss),"relative residual",float(loss/obj.const))
print("largest shift",float(t.max()),"iterations",r.nit)
print("frozen answer SHA256",digest)
# Inputs for a subsequent smoke test only; these never enter the weight design.
from scipy.ndimage import gaussian_filter,zoom
rng=np.random.default_rng(202606)
yy,xx=np.mgrid[-1:1:64j,-1:1:64j]
images=np.zeros((8,3,64,64),dtype=np.float32)
images[1]=.7
images[2]=np.stack([1.5*xx,1.5*yy,.8*(xx+yy)])
for c in range(3):
    smooth=gaussian_filter(rng.normal(size=(64,64)),5)
    images[3,c]=smooth/np.std(smooth)*.65
images[4]=np.stack([np.sin(4*np.pi*xx),np.cos(3*np.pi*yy),np.sin(2*np.pi*(xx+yy))])
images[5]=rng.normal(0,.65,(3,64,64))
for c in range(3):
    images[6,c]=zoom(rng.uniform(-1.5,1.5,(4,4)),16,order=1)
images[7]=np.stack([1.3*np.exp(-3*(xx**2+yy**2))-.4,
                    np.exp(-5*((xx-.25)**2+(yy+.2)**2))-.3,
                    .5*np.cos(2*np.pi*xx)*np.cos(2*np.pi*yy)])
images=np.clip(images,-2,2)
np.save("/work/smoke_inputs.npy",images)
