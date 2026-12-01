# WHY: Aggregate EXECUTE measurements and inspect tensor integrity; no network evaluation or fitting.
import numpy as np, json, hashlib
N=2.777888055906951
ys=[]; preds=[]; hs=[]
for k in range(1,51):
    p=np.load(f"/work/pass_{k}.npz")
    ys.append(p["source__outputs"])
    preds.append(p["half_cancel__outputs"] if k==1 else p["answer__outputs"])
    hs.append(p["source__hidden"])
y=np.concatenate(ys); pred=np.concatenate(preds); h=np.concatenate(hs)
err2=np.mean((pred-y)**2,axis=1)
r2=err2/N**2; n=len(r2)
def wilson(k,n):
    z=1.96; p=k/n; den=1+z*z/n
    center=(p+z*z/(2*n))/den
    radius=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return [float(center-radius),float(center+radius)]
agree=int(np.sum(pred.argmax(1)==y.argmax(1)))
tail=int(np.sum(r2>.01))
stats={
    "vectors":n,
    "relative_rms":float(np.sqrt(r2.mean())),
    "relative_rms_95_upper":float(np.sqrt(r2.mean()+1.96*r2.std(ddof=1)/np.sqrt(n))),
    "maximum_relative_error":float(np.sqrt(r2.max())),
    "class_agreements":agree,
    "class_agreement_wilson95":wilson(agree,n),
    "tail_events":tail,
    "tail_wilson95":wilson(tail,n),
    "relative_error_quantiles":np.quantile(np.sqrt(r2),[0,.5,.9,.95,.99,1]).tolist()
}
print(json.dumps(stats,indent=2))
with open("/work/validation.json","w") as f: json.dump(stats,f,indent=2)
m=json.load(open("/work/design.json"))
print("Active sign violations",[(i,int((h[:,i]<0).sum()),float(h[:,i].min())) for i in m["active"] if (h[:,i]<0).any()])
print("Inactive sign violations",[(i,int((h[:,i]>0).sum()),float(h[:,i].max())) for i in m["dead"] if (h[:,i]>0).any()])
a=np.load("/work/answer.npz"); original=np.load("/work/half_cancel.npz")
expected={"V":(92,128),"d":(92,),"C":(12,92),"e":(12,)}
assert set(a.files)==set(expected)
for k,shape in expected.items():
    assert a[k].shape==shape and a[k].dtype==np.float64
    assert np.all(np.isfinite(a[k])) and np.max(np.abs(a[k]))<=1e12
    assert np.array_equal(a[k],original[k])
    print(k,shape,str(a[k].dtype),"max magnitude",float(np.abs(a[k]).max()))
ids=np.r_[np.arange(4),np.load("/work/evaluation_order.npy")[:392]]
assert len(ids)==n and len(np.unique(ids))==n
z=np.load("/work/supplied.npz")
L=a["V"][80:]; shifts=a["d"][80:]
bound=np.maximum(L,0)@z["box_lo"]+np.minimum(L,0)@z["box_hi"]+shifts
print("Carrier lower bounds over full box",bound)
print("SHA256",hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())
