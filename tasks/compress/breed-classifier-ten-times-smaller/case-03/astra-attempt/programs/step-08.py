# WHY: Form downstream weight-product metrics and optimize tensor reconstruction under them.
# This uses no examples, network evaluations, or behavioral scores.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
import sys, numpy as np
from scipy.linalg import solve
sys.path.insert(0,"/work")
from weight_compression import feature_matrix,merge_layer,normalize_prototypes

z=np.load("/work/source_weights.npz"); geo=np.load("/work/geometry.npz")
raw={0:z["conv1_w"],1:z["conv2_w"],2:z["conv3_w"],
     3:np.load("/work/residual_kernel.npy"),4:z["conv5_w"],5:z["conv6_w"]}
grams={}
a=geo["head"].T@geo["head"]
grams[5]=.5*a+.5*np.diag(np.diag(a))
grams[5]/=np.diag(grams[5]).mean()
for j in range(4,-1,-1):
    w=raw[j+1]
    nxt=grams[j+1]
    a=np.zeros((w.shape[1],w.shape[1]))
    for r in range(w.shape[2]):
        for c in range(w.shape[3]):
            q=w[:,:,r,c]
            a+=q.T@nxt@q
    dc=w.sum((2,3))
    a+=.25*(dc.T@nxt@dc)
    grams[j]=.5*a+.5*np.diag(np.diag(a))
    grams[j]/=np.diag(grams[j]).mean()

code=r'''
def dc_factor_gram(k,occ,gram):
    e=k*occ[None,None,:,:]
    p=e.sum((2,3))
    dw=np.empty((k.shape[1],1,3,3))
    for i in range(k.shape[1]):
        gp=gram@p[:,i]
        denom=p[:,i]@gp
        if denom>1e-24:
            d=np.einsum('o,ohw->hw',gp,e[:,i])/denom
        else:
            d=np.zeros((3,3)); d[1,1]=1.
        dw[i,0]=d/occ
    return dw,p[:,:,None,None]

def gram_merge(k,b,nout,gram,occ,separable,seed=0,
               restarts=12,iterations=40,dc_weight=2.,bias_weight=1.):
    n=len(k)
    f=feature_matrix(k,b,occ,dc_weight,bias_weight)
    total=np.sum(f*(gram@f))
    if nout==n:
        dw,pw=dc_factor_gram(k,occ,gram)
        ck=pw*dw[:,0][None,:,:,:]
        r=f-feature_matrix(ck,b,occ,dc_weight,bias_weight)
        return ck,b.copy(),np.eye(n),dw,pw,float(np.sqrt(np.sum(r*(gram@r))/total))
    rng=np.random.default_rng(seed)
    best=None
    for trial in range(restarts):
        ck,cb,e,dw,pw,_=merge_layer(k,b,nout,np.diag(gram),occ,separable,
                          seed=seed+23*trial,restarts=2,iterations=45,
                          dc_weight=dc_weight,bias_weight=bias_weight)
        for it in range(iterations):
            cf=feature_matrix(ck,cb,occ,dc_weight,bias_weight)
            residual=f-e@cf
            loss=float(np.sum(residual*(gram@residual)))
            if best is None or loss<best[0]:
                best=(loss,ck.copy(),cb.copy(),e.copy(),
                      None if dw is None else dw.copy(),
                      None if pw is None else pw.copy())
            # Coordinate updates of a nonnegative, one-entry-per-row map.
            labels=e.argmax(1)
            scales=e[np.arange(n),labels].copy()
            counts=np.bincount(labels,minlength=nout)
            cn=np.maximum(np.sum(cf*cf,axis=1),1e-24)
            fcf=f@cf.T
            cfcf=cf@cf.T
            rcf=fcf-e@cfcf
            for sweep in range(2):
                for i in rng.permutation(n):
                    target_dots=fcf[i]+(gram[i]@rcf-gram[i,i]*rcf[i])/gram[i,i]
                    dots=np.maximum(target_dots,0)
                    benefits=dots*dots/cn
                    old=labels[i]
                    new=int(np.argmax(benefits)) if counts[old]>1 else old
                    s=max(float(dots[new]/cn[new]),1e-8)
                    if new!=old:
                        counts[old]-=1; counts[new]+=1
                    labels[i]=new; scales[i]=s
                    e[i]=0.; e[i,new]=s
                    rcf[i]=fcf[i]-s*cfcf[new]
            eg=e.T@gram
            m=eg@e
            ridge=1e-10*np.trace(m)/nout
            rhs=np.c_[k.reshape(n,-1),b]
            centroid=solve(m+ridge*np.eye(nout),eg@rhs,assume_a="pos")
            nk=centroid[:,:-1].reshape((nout,)+k.shape[1:])
            nb=centroid[:,-1]
            if separable:
                ndw,npw=dc_factor_gram(nk,occ,m)
                nk=npw*ndw[:,0][None,:,:,:]
            else:
                ndw=npw=None
            ck,cb=nk,nb
            dw,pw=ndw,npw
            # Normalize without changing the reconstructed coefficient tensors.
            norms=np.maximum(np.linalg.norm(
                feature_matrix(ck,cb,occ,dc_weight,bias_weight),axis=1),1e-12)
            ck/=norms[:,None,None,None]; cb/=norms
            e*=norms[None,:]
            if pw is not None: pw/=norms[:,None,None,None]
    loss,ck,cb,e,dw,pw=best
    return ck,cb,e,dw,pw,float(np.sqrt(loss/total))
'''
with open("/work/weight_compression.py","a") as f: f.write("\n"+code)
exec(code)

np.savez("/work/balanced_diagonal_candidate.npz",**dict(np.load("/work/answer.npz")))
answer={}; info={}
prev_e=np.eye(3); prev_delta=np.zeros(3)
for j,nout in enumerate([16,32,48,96,96,128]):
    original=geo[f"k{j}"]; occ=geo[f"o{j}"]; gram=grams[j]
    k=np.einsum('oihw,ij->ojhw',original,prev_e,optimize=True)
    dc=(original*occ[None,None]).sum((2,3))
    b=z[f"conv{j+1}_b"]+dc@prev_delta/(1.6 if j==3 else 1.)
    ck,cb,e,dw,pw,loss=gram_merge(k,b,nout,gram,occ,j>0,seed=3101+j,
                                 restarts=16,iterations=45)
    if nout<len(k):
        importance=np.diag(gram)
        balance=np.sqrt((importance[:,None]*e*e).sum(0)/
                       np.maximum((importance[:,None]*(e>0)).sum(0),1e-24))
        e/=balance[None,:]; ck*=balance[:,None,None,None]; cb*=balance
        if pw is not None: pw*=balance[:,None,None,None]
    delta=.5*(b-e@cb)
    if j==0:
        answer["stem_w"]=ck; answer["stem_b"]=cb
    else:
        answer[f"dw{j}_w"]=dw; answer[f"dw{j}_b"]=np.zeros(dw.shape[0])
        answer[f"pw{j}_w"]=pw; answer[f"pw{j}_b"]=cb
    f=feature_matrix(k,b,occ)
    residual=f-e@feature_matrix(ck,cb,occ)
    diagloss=np.sqrt(np.sum(np.diag(gram)[:,None]*residual**2)/
                     np.sum(np.diag(gram)[:,None]*f**2))
    print("Layer",j+1,"Gram error",round(loss,5),"diagonal error",round(float(diagloss),5),
          "bias residual norm",round(float(np.linalg.norm(b-e@cb)),5),flush=True)
    info[f"e{j}"]=e; info[f"d{j}"]=delta; info[f"k{j}"]=ck; info[f"b{j}"]=cb
    prev_e=e; prev_delta=delta
answer["fc_w"]=geo["head"]@prev_e
answer["fc_b"]=geo["head_b"]+geo["head"]@prev_delta
np.savez("/work/answer.npz",**{k:np.asarray(v,dtype=np.float64) for k,v in answer.items()})
np.savez("/work/gram_maps.npz",**info)
np.savez("/work/downstream_grams.npz",**{f"g{j}":grams[j] for j in grams})
print("Saved",sum(a.size for a in answer.values()),"numbers;",
      "finite",all(np.isfinite(a).all() for a in answer.values()))
