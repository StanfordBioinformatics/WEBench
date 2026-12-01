# WHY: FINALIZE_WEIGHT_TENSORS — write the chosen weight-only compression, verify its
# algebraic correction, and bound arithmetic over the entire stated input box.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
import sys,json,numpy as np
from scipy.linalg import block_diag
sys.path.insert(0,"/work")
from weight_compress_paired import coefficient_metric,metric_factor,boundary_sum

A=np.load("/work/candidate_anchor.npz")
E=np.load("/work/early_anchor.npz")
T=np.load("/work/tail_anchor.npz")
w,b,h=T["w"],T["b"],T["h"]
center=E["shared_3"]
pw=A["c4_w"][:46].copy()
pb=A["c4_b"][:46].copy()
C=block_diag(coefficient_metric(pw,E["cin"],1.),[[.25]])
L=metric_factor(C)
raw=np.c_[w.reshape(len(w),-1),b+boundary_sum(w,8)@center]
prot=np.c_[pw.reshape(46,-1),pb+boundary_sum(pw,8)@center]
V=raw@L
Q=prot@L
norm=np.linalg.norm(V,axis=1)
U=V/np.maximum(norm[:,None],1e-12)
pn=np.linalg.norm(Q,axis=1)
Q/=pn[:,None]
pw/=pn[:,None,None,None]
pb/=pn
H=h*norm[None,:]
B0=A["fc_w"][:,:46]*pn[None,:]
G=Q@Q.T
cross=U@Q.T
radial=H.sum(1)
K=G**2+.5*np.ones((46,46))+.02*np.eye(46)
rhs=H@(cross**2)+.5*radial[:,None]+.02*B0
B=np.linalg.solve(K,rhs.T).T
B-=B.mean(0,keepdims=True)
source_constant=np.sum((H.T@H)*((U@U.T)**2))
def tensor_error(coeff):
    err=source_constant+np.sum((coeff.T@coeff)*(G**2))-2*np.sum(coeff*(H@(cross**2)))
    return float(np.sqrt(max(0,err)/source_constant))
print("Quadratic parameter-tensor relative error:",tensor_error(B0),"->",tensor_error(B))

correction=.5*(h@w.reshape(len(w),-1)-B@pw.reshape(46,-1))
fb=T["hb"]+.5*(h@b-B@pb)
u,s,vt=np.linalg.svd(correction,full_matrices=False)
lv=vt[:9]*np.sqrt(s[:9,None])
lu=u[:,:9]*np.sqrt(s[:9])[None,:]
out={k:A[k].copy() for k in ["c1_w","c1_b","c2_w","c2_b","c3_w","c3_b"]}
out["c4_w"]=np.r_[pw,lv.reshape(9,48,3,3),-lv.reshape(9,48,3,3)]
out["c4_b"]=np.r_[pb,np.zeros(18)]
out["fc_w"]=np.c_[B,lu,-lu]
out["fc_b"]=fb
# Store exactly the values the float32 evaluator will use, in the required float64 containers.
out={k:np.asarray(v,dtype=np.float32).astype(np.float64) for k,v in out.items()}
shapes={"c1_w":(16,3,5,5),"c1_b":(16,),"c2_w":(32,16,3,3),"c2_b":(32,),
        "c3_w":(48,32,3,3),"c3_b":(48,),"c4_w":(64,48,3,3),"c4_b":(64,),
        "fc_w":(10,64),"fc_b":(10,)}
assert set(out)==set(shapes)
assert all(out[k].shape==shapes[k] and out[k].dtype==np.float64 for k in out)
assert all(np.isfinite(v).all() for v in out.values())
count=sum(v.size for v in out.values())
assert count==48090
original=.5*h@w.reshape(len(w),-1)
reduced=.5*out["fc_w"]@out["c4_w"].reshape(64,-1)
identity_residual=float(np.linalg.norm(original-reduced)/np.linalg.norm(original))
print("Float32-rounded linear-correction relative residual:",identity_residual)

# Interval magnitude bounds for ALL inputs with |x| <= 100, not a point evaluation.
upper=np.full(3,100.)
bounds={}
for k in range(1,5):
    upper=np.abs(out[f"c{k}_w"]).sum((2,3))@upper+np.abs(out[f"c{k}_b"])
    # Conservative inflation also covers float32 summation error.
    upper*=1.01
    bounds[f"c{k}"]=float(upper.max())
upper=1.01*(np.abs(out["fc_w"])@upper+np.abs(out["fc_b"]))
bounds["logits"]=float(upper.max())
assert max(bounds.values())<np.finfo(np.float32).max/100
np.savez("/work/answer.npz",**out)
print("Parameter count:",count)
print("Conservative absolute bounds:",bounds)
print("Written /work/answer.npz")
json.dump({"design":"anchored ensemble, weight-tensor transfer, affine depth folding, projective head with exact linear correction",
           "count":count,"linear_tensor_residual_after_float32_rounding":identity_residual,
           "interval_magnitude_bounds":bounds,"network_executions":0,
           "photo_agreement_measured":False},
          open("/work/design_record.json","w"),indent=2)
