# WHY: Compute validation metrics from EXECUTE passes 2-9 only; no weights are fitted or changed.
import numpy as np
from pathlib import Path
ys=[]; yhats=[]
for p in range(2,10):
    R=np.load(f'/work/pass_{p}.npz')
    ys.append(R['B__outputs'])
    yhats.append(R['answer__outputs'][:,:,4:])
Y=np.concatenate(ys); H=np.concatenate(yhats)
assert np.isfinite(Y).all() and np.isfinite(H).all()
lines=[]
for label,sl in [('E_B',slice(None)),('F_B',slice(192,None))]:
    a,b=Y[:,sl],H[:,sl]
    mean=a.mean(axis=(0,1))
    num=np.sum((b-a)**2,axis=(1,2))
    den=np.sum((a-mean)**2,axis=(1,2))
    ratio=num.mean()/den.mean()
    se=np.std(num-ratio*den,ddof=1)/np.sqrt(len(num))/den.mean()
    upper=np.sqrt(max(0,ratio+1.959963984540054*se))
    text=f'{label}: estimate={np.sqrt(ratio):.10g}, 95% upper={upper:.10g}, max absolute error={np.max(np.abs(a-b)):.10g}'
    print(text); lines.append(text)
    print('Per-sequence normalized error quantiles',np.quantile(np.sqrt(num/den),[0,.5,.9,1]))
C=np.load('/work/answer.npz')
expected={'W_ih':(240,8),'W_hh':(240,80),'b_ih':(240,),'b_hh':(240,),'V':(8,80),'c':(8,)}
assert set(C.files)==set(expected)
for k,shape in expected.items():
    assert C[k].shape==shape and C[k].dtype==np.float64
    assert np.isfinite(C[k]).all() and np.max(abs(C[k]))<=1e8
print('Parameters:',sum(C[k].size for k in C.files))
print('Largest parameter magnitude:',max(np.max(abs(C[k])) for k in C.files))
Path('/work/validation_summary.txt').write_text(
    'Keep A exactly; retain B nonlinear units and reconstruct B near-linear state by a weight-derived common reachable subspace. One zero padding unit.\n'
    'A exact-subnetwork equality was checked algebraically; EXECUTE pass 1 measured zero A output error.\n'
    'B validation: 64 independent public-law sequences, EXECUTE passes 2-9.\n'+'\n'.join(lines)+'\n'
    'Hidden grading sequences were not observed; the B reconstruction is approximate.\n')
