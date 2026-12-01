# WHY: Construct four fixed candidates by weight-tensor merging, affine SVD truncation,
# and exact box-positive absolute-value encoding of the affine term. No network is evaluated.
import numpy as np, json
D=np.load("/work/source_arrays.npz"); T=np.load("/work/summaries.npz"); HN=np.load("/work/hinges.npz")
S=D["src_W"]; b=D["src_b"]; A=D["src_A"]; c0=D["src_c"]
mu=T["mu"]; cov=T["cov"]; lo=D["box_lo"]; hi=D["box_hi"]
R0=HN["R"]; C0=HN["C"]; H=HN["H"]; ids=HN["ids"]
on=HN["on"]; off=HN["off"]
L=.5*A@S+.5*A[:,on]@S[on]-.5*A[:,off]@S[off]
a=c0+.5*A@b+.5*A[:,on]@b[on]-.5*A[:,off]@b[off]
ev,Q=np.linalg.eigh(cov)
root=(Q*np.sqrt(np.maximum(ev,0)))@Q.T
invroot=(Q*(1/np.sqrt(ev)))@Q.T
eh,Qh=np.linalg.eigh(H)
hroot=(Qh*np.sqrt(np.maximum(eh,0)))@Qh.T
ul,sl,vtl=np.linalg.svd(L@root,full_matrices=False)
merges=[(49,102),(55,60),(59,85),(68,111),(83,100)]
meta={}
for rank in [9,10,11,12]:
    used=set(); rows=[]; cols=[]; merge_info=[]
    for ia,ib in merges[:rank-7]:
        i=int(np.flatnonzero(ids==ia)[0]); j=int(np.flatnonzero(ids==ib)[0])
        used.update([i,j])
        sg=1. if R0[i]@H@R0[j]>=0 else -1.
        M=np.outer(C0[:,i],R0[i])+np.outer(C0[:,j],sg*R0[j])
        u,ss,_=np.linalg.svd(M@hroot,full_matrices=False)
        out=u[:,0]
        if out@(C0[:,i]+C0[:,j])<0: out=-out
        row=out@M
        rows.append(row); cols.append(out)
        merge_info.append({"pair":[ia,ib],"tensor_residual":float(np.linalg.norm(ss[1:])/np.sqrt(12))})
    for i in range(len(R0)):
        if i not in used:
            rows.append(R0[i]); cols.append(C0[:,i])
    R=np.array(rows); Ch=np.array(cols).T
    Cl=ul[:,:rank]
    Vl=(sl[:rank,None]*vtl[:rank])@invroot
    Lhat=Cl@Vl
    minlin=np.maximum(Vl,0)@lo+np.minimum(Vl,0)@hi
    dl=1.-minlin
    e=a+(L-Lhat)@mu-Cl@dl
    V=np.vstack([R[:,:128],Vl])
    d=np.r_[R[:,128],dl]
    C=np.hstack([Ch,Cl])
    assert V.shape==(88,128) and d.shape==(88,) and C.shape==(12,88) and e.shape==(12,)
    assert all(np.isfinite(z).all() and np.max(np.abs(z))<=1e12 for z in [V,d,C,e])
    path=f"/work/candidate_r{rank}.npz"
    np.savez(path,V=V.astype(np.float64),d=d.astype(np.float64),
             C=C.astype(np.float64),e=e.astype(np.float64))
    affine_rms=float(np.linalg.norm((L-Lhat)@root)/np.sqrt(12))
    meta[f"r{rank}"]={"file":path,"rank":rank,"merges":merge_info,
                       "affine_coefficient_RMS":affine_rms}
    print(path,"hinges",len(R),"affine",rank,"affine coefficient RMS",affine_rms)
    print("merge tensor residuals",merge_info)
    print("linear-unit certified lower bounds",minlin+dl)
with open("/work/designs.json","w") as f: json.dump(meta,f,indent=2)
order=np.random.default_rng(17091).permutation(512)
np.save("/work/test_order.npy",order)
for k in range(32):
    np.save(f"/work/inputs_{k:02}.npy",D["calibration"][order[16*k:16*(k+1)]])
print("Saved 32 batches of 16 unmodified calibration vectors.")
