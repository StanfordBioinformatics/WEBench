# WHY: Prepare EXECUTE-only sanity inputs and bound the frozen candidate over the entire input box; no pointwise network evaluation occurs here.
import numpy as np, hashlib, json
a=np.load("/work/answer.npz")
def affine_box(A,lo,hi,b):
    pos=np.maximum(A,0);neg=np.minimum(A,0)
    return lo@pos.T+hi@neg.T+b,hi@pos.T+lo@neg.T+b
# Interval bounds cover every input with absolute value at most 100.
radius=100*np.abs(a["E"]).sum(1)
tlo=np.maximum(a["P"]-radius,0);thi=np.maximum(a["P"]+radius,0)
ulo,uhi=affine_box(a["M"],tlo,thi,a["m"])
ulo=np.maximum(ulo,0);uhi=np.maximum(uhi,0)
glo=ulo.mean(0);ghi=uhi.mean(0)
zlo,zhi=affine_box(a["G"],glo,ghi,a["gb"])
zlo=np.maximum(zlo,0);zhi=np.maximum(zhi,0)
llo,lhi=affine_box(a["O"],zlo,zhi,a["ob"])
bound=float(max(np.abs(llo).max(),np.abs(lhi).max()))
print("Whole-domain absolute logit interval bound:",bound)
print("Well below float32 overflow:",bound<1e30)
x=np.zeros((8,3,64,64),dtype=np.float64)
x[1]=np.array([2,-2,-2])[:,None,None]
x[2]=np.array([-2,2,-2])[:,None,None]
x[3]=np.array([-2,-2,2])[:,None,None]
r,col=np.indices((64,64))
x[4]=2*((r+col)/63-1)
x[5]=2*(2*((r//4+col//4)%2)-1)
x[6]=np.random.default_rng(2026).uniform(-2,2,(3,64,64))
x[7]=100*(2*((r+col)%2)-1)
np.save("/work/sanity_inputs.npy",x.reshape(8,-1))
digest=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
json.dump({"sha256":digest,"absolute_logit_interval_bound":bound},
          open("/work/frozen_sanity_record.json","w"))
print("Frozen file SHA-256:",digest)
print("Saved 8 procedural inputs; no photographs.")
