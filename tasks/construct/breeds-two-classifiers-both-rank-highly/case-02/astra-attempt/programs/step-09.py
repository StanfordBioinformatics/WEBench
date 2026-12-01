# WHY: Write the final tensors using the revised weight-only factorization, then verify schema and domain-wide magnitude bounds.
import numpy as np
import json
from pathlib import Path

z=np.load("/work/source_weights.npz")
p=np.load("/work/compressed_prefix.npz")
r=np.load("/work/final_prototypes.npz")
mu3=np.load("/work/affine_vectors.npz")["t2_3"]
C=r["C"]; A=r["A"]; H=p["H"]
ans={k:np.array(p[k],dtype=np.float64)
     for k in ["c1_w","c1_b","c2_w","c2_b","c3_w","c3_b"]}
ans["c4_w"]=(C@p["V4"])[:,:,None,None]
ans["c4_b"]=C@p["beta4"]

R=z["t2_b4_w"].copy()
R[np.arange(96),np.arange(96),1,1]+=1
radius=np.linalg.norm((R*mu3[None,:,None,None]).reshape(96,-1),axis=1)
ref4=mu3+.20*radius
affine4=z["t2_b4_b"]+p["B4"]@mu3
M=p["M4"]
cone_ratio=np.linalg.norm(C@M,axis=1)/(C@np.linalg.norm(M,axis=1))
proto_ref=C@affine4+cone_ratio*(C@(ref4-affine4))
offset=ref4-A@proto_ref

q_w=np.repeat((H@A)[:,:,None]/64,64,axis=2).reshape(10,1024)
q_b=z["t2_fc_b"]-z["t2_fc_b"].mean()+H@offset
p_w=p["D"]@q_w
p_b=p["D"]@q_b+p["db"]
s1=z["share_t1"].astype(int); s2=z["share_t2"].astype(int)
ans["f1_w"]=np.vstack([q_w,-q_w,p_w,-p_w,q_w[s2]-p_w[s1]])
ans["f1_b"]=np.r_[q_b,-q_b,p_b,-p_b,q_b[s2]-p_b[s1]]
ans["f2_w"]=np.zeros((8,48),dtype=np.float64)
margin=.5*np.median(np.linalg.norm(H*ref4[None,:],axis=1))
ans["f2_b"]=np.full(8,-margin,dtype=np.float64)
for k in range(8):
    ans["f2_w"][k,:10]-=.10
    ans["f2_w"][k,20:30]-=.10
    ans["f2_w"][k,s2[k]]+=.90
    ans["f2_w"][k,10+s2[k]]-=.90
    ans["f2_w"][k,20+s1[k]]+=.10
    ans["f2_w"][k,30+s1[k]]-=.10
    ans["f2_w"][k,40+k]-=.80

shapes={"c1_w":(16,3,3,3),"c1_b":(16,),
        "c2_w":(32,16,3,3),"c2_b":(32,),
        "c3_w":(48,32,3,3),"c3_b":(48,),
        "c4_w":(16,48,1,1),"c4_b":(16,),
        "f1_w":(48,1024),"f1_b":(48,),
        "f2_w":(8,48),"f2_b":(8,)}
for k in shapes:
    ans[k]=np.ascontiguousarray(ans[k],dtype=np.float64)
    assert ans[k].shape==shapes[k] and np.isfinite(ans[k]).all()
assert set(ans)==set(shapes)
assert sum(a.size for a in ans.values())==69336
np.savez("/work/answer.npz",**ans)

# Conservative absolute interval propagation over all |x_i| <= 100.
upper=np.full(3,100.)
bounds={}
for j in range(1,5):
    w=ans[f"c{j}_w"].astype(np.float32).astype(np.float64)
    b=ans[f"c{j}_b"].astype(np.float32).astype(np.float64)
    upper=2*(np.abs(w).sum((2,3))@upper+np.abs(b))
    bounds[f"c{j}"]=float(upper.max())
upper=np.repeat(upper,64)
for name in ["f1","f2"]:
    w=ans[name+"_w"].astype(np.float32).astype(np.float64)
    b=ans[name+"_b"].astype(np.float32).astype(np.float64)
    upper=2*(np.abs(w)@upper+np.abs(b))
    bounds[name]=float(upper.max())
assert max(bounds.values())<1e30

notes=json.loads(Path("/work/design_notes.json").read_text())
notes["residual_weight_errors"]=r["metrics"].tolist()
notes["absolute_domain_bounds"]=bounds
notes["affine_coordinate_relative_error"]=float(
    np.linalg.norm(affine4-A@C@affine4)/np.linalg.norm(affine4))
notes["residual_reference_offset_quantiles"]=np.quantile(offset,[0,.5,1]).tolist()
Path("/work/design_notes.json").write_text(json.dumps(notes,indent=2))
print("Final answer:",[(k,ans[k].shape,str(ans[k].dtype)) for k in shapes])
print("Parameters:",sum(a.size for a in ans.values()))
print("Affine reference offset quantiles:",np.quantile(offset,[0,.5,1]))
print("Absolute bounds:",bounds)
print("No EXECUTE calls or photograph tests were run.")
