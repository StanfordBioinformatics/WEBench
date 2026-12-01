# WHY: Share a class-common affine carrier exactly, freeing one unit for a weight-selected nonlinear gate.
import numpy as np
w=np.load("/work/source_weights.npz"); z=np.load("/work/geometry.npz")
old=np.load("/work/answer.npz"); mf=np.load("/work/final_masks.npz")
m={k:np.array(mf[k]) for k in mf.files}
options=[]
for s in ["A","B"]:
    C=w[s+"_fc2_w"]-w[s+"_fc2_w"].mean(0,keepdims=True)
    score=z[s+"_fc1_delta_residual"]*np.linalg.norm(C,axis=0)/(1+z[s+"_fc1_margin"]**2)
    omitted=np.r_[m[s+"_fc1_affine"],m[s+"_fc1_off"]]
    eligible=np.setdiff1d(omitted,m[s+"_fc1_structured"])
    for i in eligible:
        options.append((float(score[i]),s,int(i)))
value,s,i=max(options)
m[s+"_fc1_nonlinear"]=np.sort(np.r_[m[s+"_fc1_nonlinear"],i])
m[s+"_fc1_affine"]=m[s+"_fc1_affine"][m[s+"_fc1_affine"]!=i]
m[s+"_fc1_off"]=m[s+"_fc1_off"][m[s+"_fc1_off"]!=i]
print("Restored gate:",s,i,"weight-only score",value)

answer={k:np.array(old[k]) for k in old.files}
answer["fc1_w"]=np.zeros((128,128),dtype=np.float64)
answer["fc1_b"]=np.zeros(128,dtype=np.float64)
answer["fc2_w"]=np.zeros((16,128),dtype=np.float64)
answer["fc2_b"]=np.zeros(16,dtype=np.float64)
Ds=[]; ds=[]; ptr=0
for n,s in enumerate(["A","B"]):
    keep=m[s+"_conv6_keep"]; nl=m[s+"_fc1_nonlinear"]; lin=m[s+"_fc1_affine"]
    F=w[s+"_fc1_w"]; b=w[s+"_fc1_b"]
    C=w[s+"_fc2_w"]-w[s+"_fc2_w"].mean(0,keepdims=True)
    cb=w[s+"_fc2_b"]-w[s+"_fc2_b"].mean()
    cols=slice(n*64,(n+1)*64); rows=slice(ptr,ptr+len(nl)); outs=slice(n*8,(n+1)*8)
    answer["fc1_w"][rows,cols]=F[np.ix_(nl,keep)]
    answer["fc1_b"][rows]=b[nl]
    answer["fc2_w"][outs,rows]=C[:,nl]
    ptr+=len(nl)
    L=np.zeros((8,128),dtype=np.float64)
    L[:,cols]=C[:,lin]@F[np.ix_(lin,keep)]
    bL=C[:,lin]@b[lin]+cb
    Ds.append(L[:7]-L[7])
    ds.append(bL[:7]-bL[7])
D=np.concatenate(Ds,axis=0); d=np.concatenate(ds)
q=np.maximum(0,-D.min(axis=0)); qb=max(0.0,float(-d.min()))
assert ptr==113
answer["fc1_w"][113:127]=D+q
answer["fc1_b"][113:127]=d+qb
answer["fc1_w"][127]=q
answer["fc1_b"][127]=qb
for n in range(2):
    for j in range(7):
        answer["fc2_w"][8*n+j,113+7*n+j]=1
    answer["fc2_w"][8*n+7,127]=1
assert answer["fc1_w"][113:].min()>=0 and answer["fc1_b"][113:].min()>=0
print("Shared-carrier weight identity residual",
      np.max(np.abs(answer["fc1_w"][113:127]-answer["fc1_w"][127]-D)),
      np.max(np.abs(answer["fc1_b"][113:127]-answer["fc1_b"][127]-d)))
for name,a in answer.items():
    assert a.dtype==np.float64 and np.isfinite(a).all() and np.abs(a).max()<=1e6
np.savez("/work/answer.npz",**answer)
np.savez("/work/final_masks.npz",**m)
print("Saved final network: 128 conv6 channels; 113 nonlinear units and 15 affine carriers.")
