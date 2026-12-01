# WHY: Summarize only EXECUTE-returned outputs and activations; no networks are run and no weights are changed.
import numpy as np
import json
N=2.140378189708433
ys=[]; yt=[]; hs=[]; ht=[]
for k in range(1,51):
    p=np.load(f'/work/pass_{k}.npz')
    ys.append(p['source__outputs']); yt.append(p['answer__outputs'])
    if 'source__hidden' in p.files:
        hs.append(p['source__hidden']); ht.append(p['answer__hidden'])
ys=np.concatenate(ys); yt=np.concatenate(yt)
sq=np.mean((yt-ys)**2,axis=1)
err=np.sqrt(sq)
n=len(err)
z=1.96
def wilson(k,n):
    p=k/n
    den=1+z*z/n
    center=(p+z*z/(2*n))/den
    radius=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return [float(center-radius),float(center+radius)]
agree=int(np.sum(ys.argmax(axis=1)==yt.argmax(axis=1)))
tails=int(np.sum(err/N>.1))
report={
    'passes':'1-50',
    'vectors':n,
    'normalized_RMS':float(np.sqrt(sq.mean())/N),
    'normalized_RMS_95_upper':float(np.sqrt(sq.mean()+z*sq.std(ddof=1)/np.sqrt(n))/N),
    'class_agreements':agree,
    'agreement_Wilson_95':wilson(agree,n),
    'tail_count':tails,
    'tail_Wilson_95':wilson(tails,n),
    'max_normalized_error':float(err.max()/N),
    'normalized_error_quantiles':np.quantile(err/N,[0,.5,.9,.95,.99,1]).tolist()
}
print(json.dumps(report,indent=2))
with open('/work/diagnostics.json','w') as f:
    json.dump(report,f,indent=2)
fixed=np.load('/work/design_details.npz')['fixed']
hs=np.concatenate(hs); ht=np.concatenate(ht)
print('Returned hidden vectors:',len(hs))
print('Fixed-sign negative counts:',dict(zip(fixed.tolist(),(hs[:,fixed]<0).sum(axis=0).tolist())))
print('Minimum returned affine-unit preactivation:',float(ht[:,-12:].min()))
