# WHY: Compile the two specialists through weight-only affine folding and joint factorization, with nonnegative carriers preserving the required ReLUs.
import numpy as np
from scipy.linalg import helmert
from pathlib import Path

head=np.load("/work/head_masks.npz")
H=helmert(8,full=False)
Q=H.T
sources=["A","B"]
masks={}
reads={}
scales={}
biases={}
matrices=[]

for s in sources:
    wc=np.asarray(W[s+"_conv6_w"]).reshape(128,-1)
    dc=wc-np.asarray(W["base_conv6_w"]).reshape(128,-1)
    _,_,vt=np.linalg.svd(dc,full_matrices=False)
    direction=-vt[0]*np.sign(vt[0].mean())
    cosine=wc@direction/np.linalg.norm(wc,axis=1)
    alignment=dc@direction/np.linalg.norm(dc,axis=1)
    down=dc.sum(1)/np.sqrt(896)/np.linalg.norm(dc,axis=1)
    lin=np.flatnonzero((cosine>.60)&(alignment>.76))
    dead=np.flatnonzero((down<-.60)&~np.isin(np.arange(128),lin))
    nl=np.setdiff1d(np.arange(128),np.r_[lin,dead])
    flin=head[s+"_fc1_linear"]
    fdead=head[s+"_fc1_dead"]
    fnl=head[s+"_fc1_nonlinear"]
    for name,idx in [("conv6_linear",lin),("conv6_dead",dead),("conv6_nonlinear",nl),
                     ("fc1_linear",flin),("fc1_dead",fdead),("fc1_nonlinear",fnl)]:
        masks[s+"_"+name]=idx

    c=np.asarray(W[s+"_fc2_w"])
    c=c-c.mean(axis=0,keepdims=True)
    read=np.vstack([W[s+"_fc1_w"][fnl],
                    H@c[:,flin]@W[s+"_fc1_w"][flin]])
    rb=np.r_[W[s+"_fc1_b"][fnl],H@c[:,flin]@W[s+"_fc1_b"][flin]]
    scale=np.r_[np.linalg.norm(c[:,fnl],axis=0),np.ones(7)]
    reads[s]=read
    scales[s]=scale
    biases[s]=rb+read[:,lin]@W[s+"_conv6_b"][lin]
    matrices.append((read[:,lin]@wc[lin])*scale[:,None])

M=np.vstack(matrices)
nconv=sum(len(masks[s+"_conv6_nonlinear"]) for s in sources)
rank=127-nconv
nhead=sum(len(masks[s+"_fc1_nonlinear"]) for s in sources)
assert nhead+14+1==128

# This metric is solely a Gram matrix of supplied conv5 weights, with an isotropic floor.
w5=np.asarray(W["base_conv5_w"]).reshape(128,-1)
G=w5@w5.T
G=G/(np.trace(G)/128)+np.eye(128)
ev,V=np.linalg.eigh(G)
sqrtG=(V*np.sqrt(ev))@V.T
invG=(V*(1/np.sqrt(ev)))@V.T
Mw=np.einsum("nck,cd->ndk",M.reshape(-1,128,7),sqrtG).reshape(len(M),-1)
U,S,Vt=np.linalg.svd(Mw,full_matrices=False)
R=np.einsum("nck,cd->ndk",Vt[:rank].reshape(rank,128,7),invG).reshape(rank,-1)
P=U[:,:rank]*S[:rank]
reconstruction=P@R
metric_error=np.linalg.norm((U[:,rank:]*S[rank:])@Vt[rank:])
print("conv6 nonlinear / affine / carrier:",nconv,rank,1)
print("fc1 nonlinear / affine / carrier:",nhead,14,1)
print("Weight factorization relative Frobenius error:",np.linalg.norm(M-reconstruction)/np.linalg.norm(M))
print("Weight factorization relative Gram-metric error:",metric_error/np.linalg.norm(Mw))

ans={}
for k in W:
    if k.startswith("base_"):
        name=k[5:]
        if name not in ["conv6_w","conv6_b","fc1_w","fc1_b","fc2_w","fc2_b"]:
            ans[name]=np.array(W[k],dtype=np.float64,copy=True)
ans["conv6_w"]=np.zeros((128,128,7,1),dtype=np.float64)
ans["conv6_b"]=np.zeros(128,dtype=np.float64)
ans["fc1_w"]=np.zeros((128,128),dtype=np.float64)
ans["fc1_b"]=np.zeros(128,dtype=np.float64)
ans["fc2_w"]=np.zeros((16,128),dtype=np.float64)
ans["fc2_b"]=np.zeros(16,dtype=np.float64)
ans["attn_q"]=np.zeros(128,dtype=np.float64)

# Nonnegative lifting implements arbitrary signed affine filters without clipping.
lift=np.maximum(0,-R.min(axis=0))
assert np.min(R+lift)>=-1e-14
ans["conv6_w"][nconv:nconv+rank]=(R+lift).reshape(rank,128,7,1)
ans["conv6_w"][127]=lift.reshape(128,7,1)

cstart=hstart=mstart=0
linear_rows=[]; linear_biases=[]
layout={}
for si,s in enumerate(sources):
    nl=masks[s+"_conv6_nonlinear"]
    fnl=masks[s+"_fc1_nonlinear"]
    n=len(nl); nh=len(fnl); nr=nh+7
    ans["conv6_w"][cstart:cstart+n]=W[s+"_conv6_w"][nl]
    ans["conv6_b"][cstart:cstart+n]=W[s+"_conv6_b"][nl]

    pre=np.zeros((nr,128),dtype=np.float64)
    pre[:,cstart:cstart+n]=reads[s][:,nl]
    coeff=P[mstart:mstart+nr]/scales[s][:,None]
    pre[:,nconv:nconv+rank]=coeff
    pre[:,127]=-coeff.sum(axis=1)

    ans["fc1_w"][hstart:hstart+nh]=pre[:nh]
    ans["fc1_b"][hstart:hstart+nh]=biases[s][:nh]
    centered=W[s+"_fc2_w"]-W[s+"_fc2_w"].mean(axis=0,keepdims=True)
    ans["fc2_w"][si*8:(si+1)*8,hstart:hstart+nh]=centered[:,fnl]
    ans["fc2_b"][si*8:(si+1)*8]=W[s+"_fc2_b"]-W[s+"_fc2_b"].mean()
    linear_rows.append(pre[nh:])
    linear_biases.append(biases[s][nh:])
    layout[s]=np.array([cstart,n,hstart,nh,mstart,nr])
    cstart+=n; hstart+=nh; mstart+=nr

L=np.vstack(linear_rows); lb=np.concatenate(linear_biases)
head_lift=np.maximum(0,-L.min(axis=0))
head_lift_b=max(0.,-lb.min())
ans["fc1_w"][nhead:nhead+14]=L+head_lift
ans["fc1_b"][nhead:nhead+14]=lb+head_lift_b
ans["fc1_w"][127]=head_lift
ans["fc1_b"][127]=head_lift_b
for si,s in enumerate(sources):
    rows=slice(si*8,(si+1)*8)
    ans["fc2_w"][rows,nhead+si*7:nhead+(si+1)*7]=Q
    ans["fc2_w"][rows,127]=-Q.sum(axis=1)

# Verify coefficient identities for the carrier mechanism (not on example inputs).
C=ans["fc2_w"][:,nhead:]
compiled_linear=C@ans["fc1_w"][nhead:]
compiled_bias=C@ans["fc1_b"][nhead:]
target_linear=np.vstack([Q@L[:7],Q@L[7:]])
target_bias=np.r_[Q@lb[:7],Q@lb[7:]]
assert np.max(np.abs(compiled_linear-target_linear))<1e-12
assert np.max(np.abs(compiled_bias-target_bias))<1e-12
assert np.min(ans["fc1_w"][nhead:])>=-1e-14
assert np.min(ans["fc1_b"][nhead:])>=-1e-14

for k,a in ans.items():
    assert a.dtype==np.float64 and np.isfinite(a).all() and np.max(np.abs(a))<=1e6
np.savez("/work/answer.npz",**ans)
np.savez("/work/merge_masks.npz",**masks,**{s+"_layout":layout[s] for s in sources})
np.savez("/work/merge_algebra.npz",M=M,R=R,P=P,L=L,lb=lb,G=G)
print("Saved /work/answer.npz")
for s in sources:
    print(s,"conv6 affine",masks[s+"_conv6_linear"])
    print(s,"conv6 suppressed",masks[s+"_conv6_dead"])
print("Largest submitted magnitude:",max(np.max(np.abs(a)) for a in ans.values()))
