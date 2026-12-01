# WHY: Measure the frozen candidate from EXECUTE results using the task's per-sequence ratio intervals; no weights are changed.
import numpy as np
from scipy.stats import norm
Y=[]; Z=[]
for i in range(1,21):
    d=np.load(f'/work/pass_{i}.npz')
    Y.append(np.concatenate([d['A__outputs'],d['B__outputs']],axis=2))
    Z.append(d['bt_scaled__outputs'] if i==1 else d['answer__outputs'])
y=np.concatenate(Y); z=np.concatenate(Z)
assert y.shape==z.shape==(96,256,8)
print("All finite:",np.all(np.isfinite(z)))
rows=[]
for group,indices in [('all_96',slice(None)),('frozen_holdout_93',slice(3,None))]:
    yy=y[indices]; zz=z[indices]
    print('\n',group)
    for j,p in enumerate(['A','B']):
        for label,sl in [('E',slice(None)),('F',slice(192,None))]:
            ref=yy[:,sl,4*j:4*j+4]
            pred=zz[:,sl,4*j:4*j+4]
            mu=ref.mean(axis=(0,1))
            num=np.sum((pred-ref)**2,axis=(1,2))
            den=np.sum((ref-mu)**2,axis=(1,2))
            ratio=num.mean()/den.mean()
            se=np.std(num-ratio*den,ddof=1)/(np.sqrt(len(num))*den.mean())
            upper=np.sqrt(ratio+norm.ppf(0.975)*se)
            value=np.sqrt(ratio)
            print(f'{label}_{p}: estimate={value:.8f}, upper95={upper:.8f}, '
                  f'RMSE={np.sqrt(num.sum()/ref.size):.8f}')
            rows.append((group,label,p,float(value),float(upper)))
np.savez('/work/validation_results.npz',reference=y,candidate=z,summary=np.array(rows))
a=np.load('/work/answer.npz'); b=np.load('/work/bt_scaled.npz')
print("\nAnswer unchanged from bt_scaled:",all(np.array_equal(a[k],b[k]) for k in a.files))
print("Maximum parameter magnitude:",max(np.max(np.abs(a[k])) for k in a.files))
