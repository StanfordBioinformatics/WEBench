# WHY: Summarize EXECUTE passes 1–50 and inspect submission tensors without evaluating a network.
import numpy as np, json, hashlib
P=[np.load(f'/work/pass_{k}.npz') for k in range(1,51)]
fs=np.concatenate([p['source__outputs'] for p in P])
ft=np.concatenate([p['answer__outputs'] for p in P])
hs=np.concatenate([p['source__hidden'] for p in P])
N=2.46139150146327
r=np.sqrt(np.mean((ft-fs)**2,axis=1))/N
n=len(r); z=1.96
def wilson(k,n):
    p=k/n
    center=(p+z*z/(2*n))/(1+z*z/n)
    radius=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return [float(center-radius),float(center+radius)]
agree=int(np.sum(fs.argmax(axis=1)==ft.argmax(axis=1)))
tail=int(np.sum(r>.1))
report={
    'execute_passes':[1,50], 'probe_count':n,
    'relative_rms':float(np.sqrt(np.mean(r*r))),
    'relative_rms_95_upper':float(np.sqrt(np.mean(r*r)+z*np.std(r*r,ddof=1)/np.sqrt(n))),
    'class_agreement_count':agree, 'class_agreement_wilson95':wilson(agree,n),
    'tail_count':tail, 'tail_wilson95':wilson(tail,n),
    'max_relative_error':float(r.max()),
}
print(json.dumps(report,indent=2))
print('Relative error quantiles',np.quantile(r,[0,.5,.9,.95,.99,1]))
positive=np.load('/work/design.npz')['positive']
print('Affine-treated units: id, negative count, minimum measured preactivation')
for i in positive:
    print(int(i),int(np.sum(hs[:,i]<0)),float(hs[:,i].min()))
F=np.load('/work/answer.npz')
print('Submission:')
for k in F.files:
    x=F[k]
    print(k,x.shape,x.dtype,'all finite',bool(np.isfinite(x).all()),'max magnitude',float(np.abs(x).max()))
report['sha256']=hashlib.sha256(open('/work/answer.npz','rb').read()).hexdigest()
with open('/work/measurement_report.json','w') as f:
    json.dump(report,f,indent=2)
