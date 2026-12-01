# WHY: Use remaining capacity for weight-selected ReLUs, then rebuild the same algebraic merge without scoring network behavior.
import numpy as np
from scipy.linalg import helmert
import shutil

shutil.copyfile("/work/answer.npz","/work/fold116.npz")
m={k:v.copy() for k,v in np.load("/work/final_fold_masks.npz").items()}
choices=[]
for p in ["A","B"]:
    C=W[p+"_conv6_w"].reshape(128,-1)
    F=W[p+"_fc1_w"]; O=W[p+"_fc2_w"]; O=O-O.mean(0)
    cp,cn=m[p+"_cp"],m[p+"_cn"]
    effective=np.concatenate([F[:,cp]@C[cp],F[:,cn]*np.linalg.norm(C[cn],axis=1)[None,:]],axis=1)
    importance=np.linalg.norm(O,axis=0)*np.linalg.norm(effective,axis=1)
    for j in np.r_[m[p+"_hp"],m[p+"_hd"]]:
        choices.append((float(importance[j]),p,int(j)))
chosen=sorted(choices,reverse=True)[:12]
print("Additional retained units (weight importance, source, index):",chosen)
for _,p,j in chosen:
    m[p+"_hn"]=np.union1d(m[p+"_hn"],[j])
    m[p+"_hp"]=np.setdiff1d(m[p+"_hp"],[j])
    m[p+"_hd"]=np.setdiff1d(m[p+"_hd"],[j])

Q=helmert(8,full=False)
records={}; allS=[]; scales=[]; output_rows=[]; row0=0
for p in ["A","B"]:
    cp,cn,hp,hn=[m[p+"_"+k] for k in ["cp","cn","hp","hn"]]
    C=W[p+"_conv6_w"].reshape(128,-1); cb=W[p+"_conv6_b"]
    F=W[p+"_fc1_w"]; fb=W[p+"_fc1_b"]
    O=W[p+"_fc2_w"]; ob=W[p+"_fc2_b"]; Oc=O-O.mean(0,keepdims=True); Co=Q@O
    E=np.vstack([F[hn],Co[:,hp]@F[hp]])
    S=E[:,cp]@C[cp]; T=E[:,cn]
    b=np.r_[fb[hn],Co[:,hp]@fb[hp]+Q@ob]+E[:,cp]@cb[cp]
    scale=np.r_[np.maximum(np.linalg.norm(Oc[:,hn],axis=0),.05),np.ones(7)]
    allS.append(S); scales.append(scale)
    output_rows.extend(range(row0+len(hn),row0+len(hn)+7))
    records[p]=dict(cp=cp,cn=cn,hp=hp,hn=hn,S=S,T=T,b=b,Oc=Oc,
                    rows=np.arange(row0,row0+len(hn)+7))
    row0+=len(hn)+7

S=np.vstack(allS); scale=np.concatenate(scales)
n_nonlin=sum(len(records[p]["cn"]) for p in ["A","B"]); rank=127-n_nonlin
_,sh,Vh=np.linalg.svd(S[output_rows],full_matrices=False)
basis=Vh[sh>sh[0]*1e-12]
one=np.ones(896); one-=basis.T@(basis@one); one/=np.linalg.norm(one)
basis=np.vstack([basis,one])
residual=S-(S@basis.T)@basis
_,ss,vr=np.linalg.svd(residual*scale[:,None],full_matrices=False)
V=np.vstack([basis,vr[:rank-len(basis)]])
V=np.linalg.qr(V.T,mode="reduced")[0].T
coeff=S@V.T; Sapprox=coeff@V

a={k[5:]:np.array(v,dtype=np.float64,copy=True) for k,v in W.items() if k.startswith("base_")}
for k,shape in [("conv6_w",(128,128,7,1)),("conv6_b",(128,)),("fc1_w",(128,128)),
                ("fc1_b",(128,)),("fc2_w",(16,128)),("fc2_b",(16,)),("attn_q",(128,))]:
    a[k]=np.zeros(shape,dtype=np.float64)
cstart=0; hstart=0
for p in ["A","B"]:
    rec=records[p]; cn=rec["cn"]; hn=rec["hn"]
    rec["cslots"]=np.arange(cstart,cstart+len(cn)); cstart+=len(cn)
    rec["hslots"]=np.arange(hstart,hstart+len(hn)); hstart+=len(hn)
    a["conv6_w"][rec["cslots"]]=W[p+"_conv6_w"][cn]
    a["conv6_b"][rec["cslots"]]=W[p+"_conv6_b"][cn]
linear_slots=np.arange(n_nonlin,n_nonlin+rank); carrier_c=127
carrier=np.maximum(0,-V.min(axis=0))
a["conv6_w"][linear_slots]=(V+carrier).reshape(rank,128,7,1)
a["conv6_w"][carrier_c]=carrier.reshape(128,7,1)

headslots=[]
for p in ["A","B"]:
    rec=records[p]; nr=len(rec["hn"])
    rec["oslots"]=np.arange(hstart,hstart+7); hstart+=7
    headslots.extend(rec["oslots"]); dest=np.r_[rec["hslots"],rec["oslots"]]
    co=coeff[rec["rows"]]
    a["fc1_w"][np.ix_(dest,rec["cslots"])]=rec["T"]
    a["fc1_w"][np.ix_(dest,linear_slots)]=co
    a["fc1_w"][dest,carrier_c]=-co.sum(1)
    a["fc1_b"][dest]=rec["b"]
    out=np.arange(8) if p=="A" else np.arange(8,16)
    a["fc2_w"][np.ix_(out,rec["hslots"])]=rec["Oc"][:,rec["hn"]]
    a["fc2_w"][np.ix_(out,rec["oslots"])]=Q.T
headslots=np.asarray(headslots); carrier_h=hstart
assert carrier_h==127
lift=np.maximum(0,-a["fc1_w"][headslots].min(0))
lift_b=max(0.,-a["fc1_b"][headslots].min())+1
a["fc1_w"][headslots]+=lift; a["fc1_b"][headslots]+=lift_b
a["fc1_w"][carrier_h]=lift; a["fc1_b"][carrier_h]=lift_b
a["fc2_w"][:8,carrier_h]=-Q.T.sum(1)
a["fc2_w"][8:,carrier_h]=-Q.T.sum(1)

# Algebraic checks only: these are identities between weight matrices.
assert np.min(a["conv6_w"][linear_slots])>=0
assert np.max(np.abs(a["conv6_w"][linear_slots].reshape(rank,-1)-a["conv6_w"][carrier_c].reshape(1,-1)-V))<1e-12
assert np.min(a["fc1_w"][headslots])>=0 and np.min(a["fc1_b"][headslots])>0
for k,v in a.items():
    assert v.dtype==np.float64 and np.all(np.isfinite(v)) and np.max(np.abs(v))<=1e6
np.savez("/work/answer.npz",**a)
np.savez("/work/final_fold_masks.npz",**m)
np.savez("/work/fold_algebra.npz",S=S,Sapprox=Sapprox,V=V,coeff=coeff,scale=scale,Q=Q,
         output_rows=np.asarray(output_rows),linear_slots=linear_slots,
         headslots=headslots,carrier_h=np.array(carrier_h))
print("conv6 counts:",n_nonlin,rank,1,"fc1 retained ReLUs:",sum(len(records[p]["hn"]) for p in ["A","B"]))
print("Weighted matrix residual absolute/relative",
      np.linalg.norm((S-Sapprox)*scale[:,None]),
      np.linalg.norm((S-Sapprox)*scale[:,None])/np.linalg.norm(S*scale[:,None]))
print("Affine-head residual",np.max(np.abs((S-Sapprox)[output_rows])))
print("Maximum parameter magnitude",max(np.max(np.abs(v)) for v in a.values()))
