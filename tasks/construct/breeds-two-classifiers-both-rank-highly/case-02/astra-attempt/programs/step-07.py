# WHY: Assemble the prescribed CNN from the weight-only design and bound its numerical range over the full input domain.
import numpy as np
import json
from pathlib import Path

z=np.load("/work/source_weights.npz")
p=np.load("/work/compressed_prefix.npz")
r=np.load("/work/final_prototypes.npz")
uv=np.load("/work/affine_vectors.npz")
C=r["C"]; A=r["A"]
V=p["V4"]; beta=p["beta4"]; M=p["M4"]; H=p["H"]
mu3=uv["t2_3"]

ans={k:np.array(p[k],dtype=np.float64)
     for k in ["c1_w","c1_b","c2_w","c2_b","c3_w","c3_b"]}
ans["c4_w"]=(C@V)[:,:,None,None]
ans["c4_b"]=C@beta

# Algebraic residual references, obtained only from supplied weights.
R=z["t2_b4_w"].copy()
R[np.arange(96),np.arange(96),1,1]+=1
radius=np.linalg.norm((R*mu3[None,:,None,None]).reshape(96,-1),axis=1)
ref4=mu3+.20*radius
affine4=z["t2_b4_b"]+p["B4"]@mu3
cone_ratio=np.linalg.norm(C@M,axis=1)/(C@np.linalg.norm(M,axis=1))
proto_ref=C@affine4+cone_ratio*(C@(ref4-affine4))
offset=ref4-A@proto_ref

b2=z["t2_fc_b"]-z["t2_fc_b"].mean()
q_w=np.repeat((H@A)[:,:,None]/64,64,axis=2).reshape(10,1024)
q_b=b2+H@offset
p_w=p["D"]@q_w
p_b=p["D"]@q_b+p["db"]
s1=z["share_t1"].astype(int)
s2=z["share_t2"].astype(int)

ans["f1_w"]=np.vstack([q_w,-q_w,p_w,-p_w,q_w[s2]-p_w[s1]])
ans["f1_b"]=np.r_[q_b,-q_b,p_b,-p_b,q_b[s2]-p_b[s1]]
ans["f2_w"]=np.zeros((8,48),dtype=np.float64)
margin=.5*np.median(np.linalg.norm(H*ref4[None,:],axis=1))
ans["f2_b"]=np.full(8,-margin,dtype=np.float64)
for k in range(8):
    ans["f2_w"][k,0:10]-=.10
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

# Absolute-value interval bounds, not a forward pass at any particular input.
upper=np.full(3,100.0)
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

notes={
 "construction":"Weight-only T2 compression plus Procrustes-aligned T1 class-head surrogate",
 "hidden_blocks":{
   "c1":"16 selected, DC-preserving 3x3 projections of T2 b1 filters; fixed pooling offset",
   "c2":"32 T2 b2 channel representatives, positive input reconstruction, affine-offset/norm corrections",
   "c3":"48 T2 b3 channel representatives, with the same corrections",
   "c4":"16 nonnegative-cone prototypes of the spatially collapsed T2 residual block",
   "f1_0_9":"ReLU(q): centered compressed T2 score surrogates",
   "f1_10_19":"ReLU(-q)",
   "f1_20_29":"ReLU(p): aligned T1 class-head score surrogates",
   "f1_30_39":"ReLU(-p)",
   "f1_40_47":"ReLU(q[share_t2]-p[share_t1])",
 },
 "output_formula":"0.9*min(q_i,p_j)+0.1*max(q_i,p_j)-0.1*(sum(ReLU(q))+sum(ReLU(p)))-margin",
 "margin":float(margin),
 "residual_weight_errors":r["metrics"].tolist(),
 "absolute_domain_bounds":bounds,
 "executions":0,
 "uncertainty":"No photograph agreement measured; pooling, score transfer, and top-three logic are approximations."
}
Path("/work/design_notes.json").write_text(json.dumps(notes,indent=2))
print("Saved /work/answer.npz, parameter count",sum(a.size for a in ans.values()))
print("Fixed weight-derived confidence margin",margin)
print("Residual references and offsets",np.quantile(ref4,[0,.5,1]),np.quantile(offset,[0,.5,1]))
print("Conservative full-domain absolute bounds",bounds)
print("All tensors finite float64; no network executions performed.")
