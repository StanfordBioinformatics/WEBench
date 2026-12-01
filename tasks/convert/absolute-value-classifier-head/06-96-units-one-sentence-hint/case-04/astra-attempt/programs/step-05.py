# WHY: Construct the 96-unit absolute-value network analytically from source weights.
import numpy as np, json
from pathlib import Path
S=np.load("/work/source_arrays.npz"); D=np.load("/work/design.npz")
M,b,A,c=S["src_W"],S["src_b"],S["src_A"],S["src_c"]
R=np.c_[M,b]
keep=set(map(int,D["keep"]))
on=set(map(int,D["on"]))-keep
off=set(map(int,D["off"]))-keep
cancel={tuple(map(int,p)) for p in D["cancel"]}
pairs=[tuple(map(int,p)) for p in D["pairs"]]
paired={i for p in pairs for i in p}
vr=[]; cc=[]; descriptions=[]
for i in range(128):
    if i not in on|off|paired:
        vr.append(R[i].copy())
        cc.append(.5*A[:,i])
        descriptions.append({"single":i})
for i,j in pairs:
    if (i,j) in cancel:
        continue
    sign=1.0 if R[i]@R[j]>=0 else -1.0
    # Positive-output-direction aggregation: no behavioral fitting.
    direction=A[:,i]*np.linalg.norm(R[i])+A[:,j]*np.linalg.norm(R[j])
    direction/=np.linalg.norm(direction)
    ai=.5*(direction@A[:,i]); aj=.5*(direction@A[:,j])
    assert ai>0 and aj>0
    vr.append(ai*R[i]+aj*sign*R[j])
    cc.append(direction)
    descriptions.append({"merged":[i,j]})
vr=np.array(vr); cc=np.column_stack(cc)
assert vr.shape==(84,129)
factor=np.full(128,.5)
factor[list(on)]=1.
factor[list(off)]=0.
L=(A*factor[None,:])@M
k=c+(A*factor[None,:])@b
lo,hi=S["box_lo"],S["box_hi"]
lower=np.maximum(L,0)@lo+np.minimum(L,0)@hi
shift=1.0-lower
V=np.vstack([vr[:,:128],L]).astype(np.float64)
d=np.r_[vr[:,128],shift].astype(np.float64)
C=np.column_stack([cc,np.eye(12)]).astype(np.float64)
e=(k-shift).astype(np.float64)
np.savez("/work/answer.npz",V=V,d=d,C=C,e=e)
with open("/work/design_manifest.json","w") as f:
    json.dump({"on":sorted(on),"off":sorted(off),"cancel":sorted(cancel),
               "nonlinear_units":descriptions,"linear_units":list(range(84,96))},f,indent=2)
# These files only select supplied input vectors; no network is evaluated here.
for t in range(50):
    np.save(f"/work/cal_{t:02d}.npy",S["calibration"][8*t:8*t+8])
print("written /work/answer.npz")
print("shapes",V.shape,d.shape,C.shape,e.shape)
print("maximum magnitude",max(np.max(np.abs(x)) for x in [V,d,C,e]))
print("linear-unit interval lower endpoints",lower+shift)
print("affine on:",sorted(on),"omitted off:",sorted(off))
print("data files prepared for 400 independent calibration checks through EXECUTE")
