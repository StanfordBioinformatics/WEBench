# WHY: Construct the merged network by conditional ReLU folding, weight-only subspace compression, and exact nonnegative lifting.
import numpy as np
from scipy.linalg import helmert

m=dict(np.load("/work/fold_masks.npz"))
# Preserve strong task-update directions even if negative on the synthetic probes.
for p in ["A","B"]:
    dc=W[p+"_conv6_w"].reshape(128,-1)-W["base_conv6_w"].reshape(128,-1)
    u,s,v=np.linalg.svd(dc,full_matrices=False)
    t=u[:,0]*s[0]
    if t.mean()<0: t=-t
    rescued=m[p+"_cd"][t[m[p+"_cd"]]<-.15]
    m[p+"_cd"]=np.setdiff1d(m[p+"_cd"],rescued)
    m[p+"_cn"]=np.union1d(m[p+"_cn"],rescued)
    print(p,"retained strong negative-update directions:",rescued)

Q=helmert(8,full=False)
records={}
allS=[]; allscale=[]; output_rows=[]; row0=0
for p in ["A","B"]:
    cp,cn,hp,hn=[m[p+"_"+k] for k in ["cp","cn","hp","hn"]]
    C=W[p+"_conv6_w"].reshape(128,-1); cb=W[p+"_conv6_b"]
    F=W[p+"_fc1_w"]; fb=W[p+"_fc1_b"]
    O=W[p+"_fc2_w"]; ob=W[p+"_fc2_b"]
    Oc=O-O.mean(axis=0,keepdims=True)
    Co=Q@O
    E=np.vstack([F[hn],Co[:,hp]@F[hp]])
    S=E[:,cp]@C[cp]
    T=E[:,cn]
    b=np.r_[fb[hn],Co[:,hp]@fb[hp]+Q@ob]+E[:,cp]@cb[cp]
    scale=np.r_[np.maximum(np.linalg.norm(Oc[:,hn],axis=0),.05),np.ones(7)]
    allS.append(S); allscale.append(scale)
    outidx=np.arange(row0+len(hn),row0+len(hn)+7)
    output_rows.extend(outidx)
    records[p]=dict(cp=cp,cn=cn,hp=hp,hn=hn,S=S,T=T,b=b,Oc=Oc,
                    rows=np.arange(row0,row0+len(hn)+7))
    row0+=len(hn)+7

S=np.vstack(allS); scale=np.concatenate(allscale)
n_nonlin=sum(len(records[p]["cn"]) for p in ["A","B"])
rank=128-n_nonlin-1
# Preserve the affine class-contrast maps exactly.
_,sh,Vh=np.linalg.svd(S[output_rows],full_matrices=False)
headrank=int(np.sum(sh>sh[0]*1e-12))
basis=Vh[:headrank]
# Also preserve the uniform input direction exactly, preventing common-mode truncation.
one=np.ones(896); one-=basis.T@(basis@one)
one/=np.linalg.norm(one)
basis=np.vstack([basis,one])
residual=S-(S@basis.T)@basis
_,ss,vr=np.linalg.svd(residual*scale[:,None],full_matrices=False)
V=np.vstack([basis,vr[:rank-len(basis)]])
# Remove roundoff in the orthonormal basis without changing its subspace.
V=np.linalg.qr(V.T,mode="reduced")[0].T
coeff=S@V.T
Sapprox=coeff@V
print("conv6 nonlinear / linear / carrier",n_nonlin,rank,1)
print("weighted weight-space relative error",
      np.linalg.norm((S-Sapprox)*scale[:,None])/np.linalg.norm(S*scale[:,None]))
print("affine-head matrix residual",np.max(np.abs((S-Sapprox)[output_rows])))
print("uniform-direction residual",np.max(np.abs((S-Sapprox)@np.ones(896))))

a={k[5:]:np.array(v,dtype=np.float64,copy=True) for k,v in W.items() if k.startswith("base_")}
a["conv6_w"]=np.zeros((128,128,7,1),dtype=np.float64)
a["conv6_b"]=np.zeros(128,dtype=np.float64)
a["fc1_w"]=np.zeros((128,128),dtype=np.float64)
a["fc1_b"]=np.zeros(128,dtype=np.float64)
a["fc2_w"]=np.zeros((16,128),dtype=np.float64)
a["fc2_b"]=np.zeros(16,dtype=np.float64)
a["attn_q"]=np.zeros(128,dtype=np.float64)

cstart=0; hstart=0
for p in ["A","B"]:
    rec=records[p]; cn=rec["cn"]; hn=rec["hn"]
    rec["cslots"]=np.arange(cstart,cstart+len(cn)); cstart+=len(cn)
    rec["hslots"]=np.arange(hstart,hstart+len(hn)); hstart+=len(hn)
    a["conv6_w"][rec["cslots"]]=W[p+"_conv6_w"][cn]
    a["conv6_b"][rec["cslots"]]=W[p+"_conv6_b"][cn]

linear_slots=np.arange(n_nonlin,n_nonlin+rank)
carrier_c=127
carrier=np.maximum(0,-V.min(axis=0))
a["conv6_w"][linear_slots]=(V+carrier).reshape(rank,128,7,1)
a["conv6_w"][carrier_c]=carrier.reshape(128,7,1)
assert np.min(a["conv6_w"][linear_slots])>=0

headslots=[]
for p in ["A","B"]:
    rec=records[p]; nr=len(rec["hn"])
    rec["oslots"]=np.arange(hstart,hstart+7); hstart+=7
    headslots.extend(rec["oslots"])
    dest=np.r_[rec["hslots"],rec["oslots"]]
    C=coeff[rec["rows"]]
    a["fc1_w"][np.ix_(dest,rec["cslots"])]=rec["T"]
    a["fc1_w"][np.ix_(dest,linear_slots)]=C
    a["fc1_w"][dest,carrier_c]=-C.sum(axis=1)
    a["fc1_b"][dest]=rec["b"]
    out=np.arange(8) if p=="A" else np.arange(8,16)
    a["fc2_w"][np.ix_(out,rec["hslots"])]=rec["Oc"][:,rec["hn"]]
    a["fc2_w"][np.ix_(out,rec["oslots"])]=Q.T

# A second nonnegative lift represents all affine contrast outputs exactly.
headslots=np.array(headslots)
carrier_h=hstart
lift=np.maximum(0,-a["fc1_w"][headslots].min(axis=0))
lift_b=max(0.,-a["fc1_b"][headslots].min())+1.
a["fc1_w"][headslots]+=lift
a["fc1_b"][headslots]+=lift_b
a["fc1_w"][carrier_h]=lift
a["fc1_b"][carrier_h]=lift_b
for p in ["A","B"]:
    out=np.arange(8) if p=="A" else np.arange(8,16)
    a["fc2_w"][out,carrier_h]=-Q.T.sum(axis=1)
assert np.min(a["fc1_w"][headslots])>=0 and np.min(a["fc1_b"][headslots])>0
assert carrier_h<128
for k,v in a.items():
    assert v.dtype==np.float64 and np.all(np.isfinite(v)) and np.max(np.abs(v))<=1e6
np.savez("/work/answer.npz",**a)
np.savez("/work/final_fold_masks.npz",**m)
np.savez("/work/fold_algebra.npz",S=S,Sapprox=Sapprox,V=V,coeff=coeff,scale=scale,Q=Q,
         output_rows=np.array(output_rows),linear_slots=linear_slots,
         headslots=headslots,carrier_h=np.array(carrier_h))
print("fc1 used",carrier_h+1,"maximum parameter magnitude",max(np.max(np.abs(v)) for v in a.values()))
print("Wrote /work/answer.npz")
