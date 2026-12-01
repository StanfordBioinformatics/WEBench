# WHY: FINAL_AUDIT summarizes EXECUTE records and verifies weight-level algebra and box bounds without running a network.
import numpy as np, json, hashlib
ps=[np.load(f'/work/pass_{j}.npz') for j in range(1,51)]
y=np.concatenate([p['source__outputs'] for p in ps])
yh=np.concatenate([p['answer__outputs'] for p in ps])
N=2.821890796522425
e2=np.mean((y-yh)**2,axis=1)/N**2
n=len(e2)
agree=np.argmax(y,axis=1)==np.argmax(yh,axis=1)
tail=e2>.01
def wilson(k,n):
    z=1.96; p=k/n; den=1+z*z/n
    mid=(p+z*z/(2*n))/den
    rad=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return [float(max(0,mid-rad)),float(min(1,mid+rad))]
report=dict(
    measured_vectors=n,
    relative_RMS=float(np.sqrt(e2.mean())),
    relative_RMS_upper=float(np.sqrt(e2.mean()+1.96*e2.std(ddof=1)/np.sqrt(n))),
    class_agreements=int(agree.sum()),
    class_agreement_Wilson=wilson(agree.sum(),n),
    tail_count=int(tail.sum()),
    tail_Wilson=wilson(tail.sum(),n),
    maximum_relative_error=float(np.sqrt(e2.max()))
)
print(json.dumps(report,indent=2))
print('relative error quantiles',np.quantile(np.sqrt(e2),[.5,.9,.95,.99,1]))
pos=np.load('/work/plan.npz')['positive']
hs=np.concatenate([p['source__hidden'][:,pos] for p in ps])
print('affine approximation negative counts',dict(zip(pos.tolist(),(hs<0).sum(axis=0).tolist())))
z=np.load('/work/source_arrays.npz')
q=np.load('/work/answer.npz'); plan=np.load('/work/plan.npz')
V,d,C,e=[q[k] for k in ['V','d','C','e']]
carrier_min=d[-12:]+np.minimum(V[-12:]*z['box_lo'],V[-12:]*z['box_hi']).sum(axis=1)
print('carrier lower bounds',carrier_min)
print('affine matrix residual',np.max(np.abs(C[:,-12:]@V[-12:]-plan['B'])))
print('affine constant residual',np.max(np.abs(e+C[:,-12:]@d[-12:]-plan['k'])))
print('schema',{k:(q[k].shape,str(q[k].dtype)) for k in q.files})
print('max magnitude',max(float(np.max(np.abs(q[k]))) for k in q.files))
report['answer_sha256']=hashlib.sha256(open('/work/answer.npz','rb').read()).hexdigest()
with open('/work/validation_report.json','w') as f: json.dump(report,f,indent=2)
