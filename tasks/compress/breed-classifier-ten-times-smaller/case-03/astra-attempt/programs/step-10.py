# WHY: Rebuild with a coefficient-only metric that emphasizes bias and channel-DC preservation.
# All selection is by tensor reconstruction loss, never by network behavior.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
import sys, numpy as np
sys.path.insert(0,"/work")
import weight_compression as wc

extra=r'''
CROSS_CHANNEL_WEIGHT=0.
def feature_matrix(k,b,occ,dc_weight=2.,bias_weight=1.):
    e=k*occ[None,None,:,:]
    dc=e.sum((2,3))
    return np.concatenate([e.reshape(len(k),-1),
        np.sqrt(dc_weight)*dc,
        np.sqrt(CROSS_CHANNEL_WEIGHT)*dc.sum(1)[:,None],
        bias_weight*b[:,None]],axis=1)
'''
with open("/work/weight_compression.py","a") as f: f.write("\n"+extra)
exec(extra,wc.__dict__)

z=np.load("/work/source_weights.npz")
geo=np.load("/work/geometry_bounded_head.npz")
raw={0:z["conv1_w"],1:z["conv2_w"],2:z["conv3_w"],
     3:np.load("/work/residual_kernel.npy"),4:z["conv5_w"],5:z["conv6_w"]}
grams={}
a=geo["head"].T@geo["head"]
grams[5]=.5*a+.5*np.diag(np.diag(a))
grams[5]/=np.diag(grams[5]).mean()
for j in range(4,-1,-1):
    w=raw[j+1]; nxt=grams[j+1]
    a=np.zeros((w.shape[1],w.shape[1]))
    for r in range(w.shape[2]):
        for c in range(w.shape[3]):
            q=w[:,:,r,c]; a+=q.T@nxt@q
    dc=w.sum((2,3)); a+=.25*(dc.T@nxt@dc)
    grams[j]=.5*a+.5*np.diag(np.diag(a))
    grams[j]/=np.diag(grams[j]).mean()

np.savez("/work/gram_original_metric_candidate.npz",**dict(np.load("/work/answer.npz")))
answer={}; info={}
prev_e=np.eye(3); prev_delta=np.zeros(3)
for j,nout in enumerate([16,32,48,96,96,128]):
    original=geo[f"k{j}"]; occ=geo[f"o{j}"]; gram=grams[j]
    wc.CROSS_CHANNEL_WEIGHT=0. if j==0 else .25
    bw=1. if j==0 else 2.
    k=np.einsum('oihw,ij->ojhw',original,prev_e,optimize=True)
    dc=(original*occ[None,None]).sum((2,3))
    b=z[f"conv{j+1}_b"]+dc@prev_delta/(1.6 if j==3 else 1.)
    ck,cb,e,dw,pw,loss=wc.gram_merge(k,b,nout,gram,occ,j>0,seed=55301+j,
                   restarts=40,iterations=70,dc_weight=2.,bias_weight=bw)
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
    dc_source=(k*occ[None,None]).sum((2,3))
    dc_target=e@(ck*occ[None,None]).sum((2,3))
    total_mass_error=np.linalg.norm((dc_source-dc_target).sum(1))
    bias_error=np.linalg.norm(b-e@cb)
    print("Layer",j+1,"coefficient Gram error",round(loss,5),
          "bias residual norm",round(float(bias_error),5),
          "channel-DC residual norm",round(float(total_mass_error),5),flush=True)
    info[f"e{j}"]=e; info[f"d{j}"]=delta; info[f"k{j}"]=ck; info[f"b{j}"]=cb
    prev_e=e; prev_delta=delta
answer["fc_w"]=geo["head"]@prev_e
answer["fc_b"]=geo["head_b"]+geo["head"]@prev_delta
np.savez("/work/answer.npz",**{k:np.asarray(v,dtype=np.float64) for k,v in answer.items()})
np.savez("/work/final_maps.npz",**info)
np.savez("/work/final_grams.npz",**{f"g{j}":grams[j] for j in grams})
print("Numbers",sum(a.size for a in answer.values()),"all finite",
      all(np.isfinite(a).all() for a in answer.values()))
