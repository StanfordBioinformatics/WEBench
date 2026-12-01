# WHY: Construct a fixed-width merged network by weight-only gate hypotheses,
# algebraic layer folding, and low-rank decomposition of composed weight matrices.
import numpy as np
from scipy.linalg import helmert
import json

geo=np.load("/work/weight_geometry.npz")
gates={}
risk=[]
for s in ["A","B"]:
    c=geo[s+"_coord"]; f=W[s+"_fc1_w"];o=W[s+"_fc2_w"]
    oc=o-o.mean(0,keepdims=True)
    on=np.linalg.norm(oc,axis=0);fn=np.linalg.norm(f,axis=1)
    proj=f[:,c[:,0]<-.8].sum(1)/np.sqrt(sum(c[:,0]<-.8))
    db=W[s+"_fc1_b"]-W["base_fc1_b"]
    p6=(c[:,0]<-.8)&(geo[s+"_shrink"]<-.20)
    n6=(c[:,0]>-.5)&(c[:,1]>.30 if s=="A" else c[:,1]<-.30)&(geo[s+"_residual"]<.65)
    # Large positive bias changes are retained as evidence of specialist-specific units.
    p1=(fn<1.10)&(proj>.10)&(db<=.06)
    n1=(proj<-.04)&(db<=.025)&(on<.24)
    gates[s]=dict(p6=p6,n6=n6,p1=p1,n1=n1)
    for j in np.flatnonzero(n1):
        risk.append((float(on[j]*fn[j]/abs(proj[j])),s,int(j)))
remain=sum(int(np.sum(~(v["p1"]|v["n1"]))) for v in gates.values())
spare=113-remain
assert spare>=0,(remain,spare)
for _,s,j in sorted(risk,reverse=True)[:spare]:
    gates[s]["n1"][j]=False

Q=helmert(8,full=False).T   # Orthogonal coordinates for the seven class contrasts.
parts=[]; kernels=[]; scales=[]; n6total=0; n1total=0; rows=0; linear_rows=[]
for s in ["A","B"]:
    d=gates[s]
    i6=np.flatnonzero(~(d["p6"]|d["n6"])); l6=np.flatnonzero(d["p6"])
    i1=np.flatnonzero(~(d["p1"]|d["n1"])); l1=np.flatnonzero(d["p1"])
    F=W[s+"_fc1_w"]; b=W[s+"_fc1_b"]
    O=Q.T@W[s+"_fc2_w"]; ob=Q.T@W[s+"_fc2_b"]
    linear=O[:,l1]@F[l1]
    linear_b=ob+O[:,l1]@b[l1]
    P=np.concatenate([F[i1],linear])
    pb=np.r_[b[i1],linear_b]+P[:,l6]@W[s+"_conv6_b"][l6]
    C=P[:,l6]@W[s+"_conv6_w"][l6].reshape(len(l6),-1)
    scale=np.r_[np.maximum(np.linalg.norm(O[:,i1],axis=0),.1),np.ones(7)]
    part=dict(s=s,i6=i6,l6=l6,i1=i1,l1=l1,P=P,pb=pb,O=O,
              cstart=n6total,rstart=rows)
    parts.append(part);kernels.append(C);scales.append(scale)
    linear_rows.extend(range(rows+len(i1),rows+len(i1)+7))
    n6total+=len(i6);n1total+=len(i1);rows+=len(i1)+7
C=np.concatenate(kernels); scale=np.concatenate(scales)
rank=127-n6total
assert n1total==113 and rows==127
assert rank>14

# Preserve all direct linear output paths exactly in weight space.
_,ss,vh=np.linalg.svd(C[linear_rows],full_matrices=False)
r0=int(np.sum(ss>1e-10))
V0=vh[:r0]
residual=C-(C@V0.T)@V0
_,sr,vr=np.linalg.svd(scale[:,None]*residual,full_matrices=False)
V=np.concatenate([V0,vr[:rank-r0]])
# Re-orthogonalize to remove floating-point projection noise.
V=np.linalg.qr(V.T,mode="reduced")[0].T
T=C@V.T
err=C-T@V

answer={k[5:]:np.array(v,dtype=np.float64,copy=True)
        for k,v in W.items() if k.startswith("base_")}
answer["conv6_w"]=np.zeros((128,128,7,1),dtype=np.float64)
answer["conv6_b"]=np.zeros(128,dtype=np.float64)
answer["attn_q"]=np.zeros(128,dtype=np.float64)
answer["fc1_w"]=np.zeros((128,128),dtype=np.float64)
answer["fc1_b"]=np.zeros(128,dtype=np.float64)
answer["fc2_w"]=np.zeros((16,128),dtype=np.float64)
answer["fc2_b"]=np.zeros(16,dtype=np.float64)

for part in parts:
    s=part["s"]; ids=part["i6"]; cs=part["cstart"]
    answer["conv6_w"][cs:cs+len(ids)]=W[s+"_conv6_w"][ids]
    answer["conv6_b"][cs:cs+len(ids)]=W[s+"_conv6_b"][ids]

# All these added convolution kernels are nonnegative, hence their ReLUs
# are exact identities for the nonnegative conv5 tensor, on every input.
carrier=np.maximum(0,-V.min(axis=0))
answer["conv6_w"][n6total:127]=(V+carrier).reshape(rank,128,7,1)
answer["conv6_w"][127]=carrier.reshape(128,7,1)

for gi,part in enumerate(parts):
    s=part["s"];i6=part["i6"];i1=part["i1"]
    cs=part["cstart"];rs=part["rstart"];nr=len(i1)+7
    answer["fc1_w"][rs:rs+nr,cs:cs+len(i6)]=part["P"][:,i6]
    answer["fc1_w"][rs:rs+nr,n6total:127]=T[rs:rs+nr]
    answer["fc1_w"][rs:rs+nr,127]=-T[rs:rs+nr].sum(1)
    answer["fc1_b"][rs:rs+nr]=part["pb"]
    outrows=slice(gi*8,(gi+1)*8)
    answer["fc2_w"][outrows,rs:rs+len(i1)]=Q@part["O"][:,i1]
    answer["fc2_w"][outrows,rs+len(i1):rs+nr]=Q
    answer["fc2_w"][outrows,127]=-Q.sum(1)

# One shared carrier also keeps the fourteen linear fc1 readouts nonnegative.
linear_rows=np.asarray(linear_rows,dtype=int)
carrier1=np.maximum(0,-answer["fc1_w"][linear_rows].min(axis=0))
carrier1_b=max(0.,-float(answer["fc1_b"][linear_rows].min()))
answer["fc1_w"][linear_rows]+=carrier1
answer["fc1_b"][linear_rows]+=carrier1_b
answer["fc1_w"][127]=carrier1
answer["fc1_b"][127]=carrier1_b

for name,a in answer.items():
    assert a.dtype==np.float64 and np.isfinite(a).all() and np.max(abs(a))<=1e6
np.savez("/work/answer.npz",**answer)
np.savez("/work/folded_v1.npz",**answer)
np.savez("/work/final_gates.npz",**{s+"_"+k:v for s,d in gates.items() for k,v in d.items()})
manifest={
    "conv6_nonlinear":n6total,"conv6_linear_basis":rank,"conv6_carrier":1,
    "fc1_nonlinear":n1total,"fc1_linear_contrasts":14,"fc1_carrier":1,
    "exact_direct_linear_rank":r0,
    "weighted_kernel_relative_error":float(np.linalg.norm(scale[:,None]*err)/np.linalg.norm(scale[:,None]*C)),
    "direct_linear_kernel_max_error":float(np.max(abs(err[linear_rows]))),
    "groups":{p["s"]:{k:p[k].tolist() for k in ["i6","l6","i1","l1"]} for p in parts}
}
with open("/work/design.json","w") as f:json.dump(manifest,f,indent=2)
print(json.dumps({k:v for k,v in manifest.items() if k!="groups"},indent=2))
for p in parts: print(p["s"],"retained c6",len(p["i6"]),"retained fc1",len(p["i1"]))
print("Maximum absolute submitted weight",max(float(np.max(abs(v))) for v in answer.values()))
print("Saved /work/answer.npz")
