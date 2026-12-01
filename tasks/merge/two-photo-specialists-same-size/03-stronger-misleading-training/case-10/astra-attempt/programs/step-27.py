# WHY: Construct the fixed-width merge by explicit mean/residual algebra and weight-only low-rank factorization.
import numpy as np, json
from scipy.sparse.csgraph import connected_components

Z=np.load("/work/source_weights.npz")
S=np.load("/work/sign_measurements.npz")
parts={}
for p in ["A","B"]:
    z6=np.concatenate([np.load(f"/work/pass_{i}.npz")[f"pre6_{p}__conv6"] for i in [10,11]])
    z6=(z6-64).transpose(1,0,2,3).reshape(128,-1)
    z1=np.concatenate([np.load(f"/work/pass_{i}.npz")[f"probe_{p}__fc1"] for i in range(2,10)]).T-64
    def largest_component(x, threshold):
        _, lab=connected_components(np.corrcoef(x)>threshold,directed=False)
        ids,counts=np.unique(lab,return_counts=True)
        return np.flatnonzero(lab==ids[np.argmax(counts)])
    p6=largest_component(z6,.9)
    p1=largest_component(z1,.95)
    ratio=np.linalg.norm(Z[p+"_fc1_w"],axis=0)/np.linalg.norm(Z["base_fc1_w"],axis=0)
    d6=np.setdiff1d(np.flatnonzero((S[p+"_conv6_rate"]<=.05)&(ratio<=1.3)),p6)
    upd=np.linalg.norm(Z[p+"_fc1_w"]-Z["base_fc1_w"],axis=1)
    d1=np.setdiff1d(np.flatnonzero((S[p+"_fc1_rate"]<=.125)&(upd<=.5)),p1)
    r6=np.setdiff1d(np.arange(128),np.union1d(p6,d6))
    r1=np.setdiff1d(np.arange(128),np.union1d(p1,d1))
    parts[p]={"p6":p6,"d6":d6,"r6":r6,"p1":p1,"d1":d1,"r1":r1}
    print(p,{k:len(v) for k,v in parts[p].items()})

# Reconstruct virtual specialist pooled features as T*g_nonlin + affine(L,b6).
Tcols=[]; W6n=[]; b6n=[]
L6=np.zeros((256,896)); cb6=np.zeros(256)
for si,p in enumerate(["A","B"]):
    off=128*si
    w=Z[p+"_conv6_w"].reshape(128,896); b=Z[p+"_conv6_b"]
    P=parts[p]["p6"]; R=parts[p]["r6"]
    for j in R:
        t=np.zeros(256); t[off+j]=1
        Tcols.append(t); W6n.append(w[j]); b6n.append(b[j])
    mw=w[P].mean(0); mb=b[P].mean()
    t=np.zeros(256); t[off+P]=1
    Tcols.append(t); W6n.append(mw); b6n.append(mb)
    L6[off+P]=w[P]-mw
    cb6[off+P]=b[P]-mb
T=np.stack(Tcols,axis=1); W6n=np.stack(W6n); b6n=np.array(b6n)
n6=len(W6n)
rank6=128-n6-1
assert rank6>0

# Virtual fc1: retain independent ReLUs and one mean ReLU per coactive group.
Hrows=[]; Hbias=[]; Ocols=[]
J=np.zeros((16,256)); bout=np.zeros(16)
for si,p in enumerate(["A","B"]):
    off=si*128; out=slice(si*8,(si+1)*8)
    w1=Z[p+"_fc1_w"]; b1=Z[p+"_fc1_b"]
    w2=Z[p+"_fc2_w"]-Z[p+"_fc2_w"].mean(0,keepdims=True)
    b2=Z[p+"_fc2_b"]-Z[p+"_fc2_b"].mean()
    P=parts[p]["p1"]; R=parts[p]["r1"]
    for j in R:
        row=np.zeros(256); row[off:off+128]=w1[j]
        oc=np.zeros(16); oc[out]=w2[:,j]
        Hrows.append(row); Hbias.append(b1[j]); Ocols.append(oc)
    mw=w1[P].mean(0); mb=b1[P].mean()
    row=np.zeros(256); row[off:off+128]=mw
    oc=np.zeros(16); oc[out]=w2[:,P].sum(1)
    Hrows.append(row); Hbias.append(mb); Ocols.append(oc)
    J[out,off:off+128]=w2[:,P]@(w1[P]-mw)
    bout[out]=b2+w2[:,P]@(b1[P]-mb)
H=np.stack(Hrows); hb=np.array(Hbias); O=np.stack(Ocols,axis=1)
nh=len(H)
rank1=128-nh-1
assert rank1>=2

# Architecture-derived metric for affine convolution followed by uniform pooling.
sp=np.array([[float(0<=r-(k-3)<8) for k in range(7)] for r in range(8)])
K=sp.T@sp/8.0
chol=np.linalg.cholesky(K)
invchol=np.linalg.inv(chol)
def whiten(w):
    return np.einsum("oik,kl->oil",w.reshape(-1,128,7),chol).reshape(len(w),896)
def unwhiten(w):
    return np.einsum("oik,kl->oil",w.reshape(-1,128,7),invchol).reshape(len(w),896)

# Balanced per-group rank reduction of the affine fc1 readout.
# Its metric is built solely from kernels, composed kernels, and architecture.
nonlin_scale=np.linalg.norm(whiten(W6n),axis=1)
Jnon=J@T; Jlin=J@L6
proxy=np.concatenate([Jnon*nonlin_scale[None,:],whiten(Jlin)],axis=1)
ranks=[rank1//2,rank1//2]
if rank1%2:
    next_sv=[]
    for si in range(2):
        ss=np.linalg.svd(proxy[8*si:8*si+8],compute_uv=False)
        next_sv.append(ss[ranks[si]] if ranks[si]<len(ss) else 0.0)
    ranks[int(np.argmax(next_sv))]+=1
Uout=np.zeros((16,rank1)); col=0; report={}
for si,p in enumerate(["A","B"]):
    u,ss,_=np.linalg.svd(proxy[si*8:si*8+8],full_matrices=False)
    r=ranks[si]
    Uout[si*8:si*8+8,col:col+r]=u[:,:r]
    report[p+"_affine_fc1_retained_energy"]=float(np.sum(ss[:r]**2)/np.sum(ss**2))
    report[p+"_affine_fc1_singular_values"]=ss.tolist()
    col+=r
Jlat=Uout.T@J

# Factor affine conv6 contributions, weighted by downstream readout norms.
MH=H@L6; MJ=Jlat@L6
M=np.concatenate([MH,MJ],axis=0)
sc=np.concatenate([np.maximum(np.linalg.norm(O,axis=0),1e-6),np.ones(rank1)])
Mt=whiten(M)*sc[:,None]
u,ss,vt=np.linalg.svd(Mt,full_matrices=False)
basis=unwhiten(vt[:rank6])
coef=(u[:,:rank6]*ss[:rank6])/sc[:,None]
bn=np.linalg.norm(basis,axis=1)
basis/=bn[:,None]; coef*=bn[None,:]
q6=np.maximum(0,-basis.min(0))
W6=np.concatenate([W6n,basis+q6,q6[None,:]],axis=0).reshape(128,128,7,1)
b6=np.concatenate([b6n,np.zeros(rank6+1)])

CH=coef[:nh]; CJ=coef[nh:]
Hw=np.concatenate([H@T,CH,-CH.sum(1,keepdims=True)],axis=1)
Hb=hb+H@cb6
Jw=np.concatenate([Jlat@T,CJ,-CJ.sum(1,keepdims=True)],axis=1)
bout=bout+J@cb6

# Exact nonnegative-carrier encoding of the final affine directions.
q1=np.maximum(0,-Jw.min(0))
F1w=np.concatenate([Hw,Jw+q1,q1[None,:]],axis=0)
F1b=np.concatenate([Hb,np.zeros(rank1+1)])
F2w=np.concatenate([O,Uout,-Uout.sum(1,keepdims=True)],axis=1)
assert F1w.shape==(128,128) and F2w.shape==(16,128)
assert W6.shape==(128,128,7,1)
assert np.min(W6[n6:])>=0 and np.min(F1w[nh:])>=0

D={k[5:]:np.array(Z[k],dtype=np.float64) for k in Z.files if k.startswith("base_")}
D.update(conv6_w=W6,conv6_b=b6,attn_q=np.zeros(128),
         fc1_w=F1w,fc1_b=F1b,fc2_w=F2w,fc2_b=bout)
D={k:np.asarray(v,dtype=np.float64) for k,v in D.items()}
for k,v in D.items():
    assert np.isfinite(v).all() and np.max(np.abs(v))<=1e6,(k,np.max(np.abs(v)))
np.savez("/work/answer.npz",**D)
report.update(conv6_nonlinear_units=n6,conv6_affine_rank=rank6,
              fc1_nonlinear_units=nh,fc1_affine_ranks=ranks,
              conv6_weight_retained_energy=float(np.sum(ss[:rank6]**2)/np.sum(ss**2)),
              maximum_weight=float(max(np.max(np.abs(v)) for v in D.values())),
              partitions={p:{k:v.tolist() for k,v in a.items()} for p,a in parts.items()})
with open("/work/merge_design.json","w") as f:
    json.dump(report,f,indent=2)
np.savez("/work/merge_algebra.npz",T=T,L6=L6,cb6=cb6,H=H,hb=hb,O=O,J=J,
         Uout=Uout,basis=basis,coef=coef,sc=sc,chol=chol)
print(json.dumps({k:v for k,v in report.items() if k!="partitions"},indent=2))
print("Wrote /work/answer.npz")
