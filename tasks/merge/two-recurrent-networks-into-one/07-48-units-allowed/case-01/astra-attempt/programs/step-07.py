# WHY: Analyze EXECUTE outputs and recorded states for the already-fixed candidate; no fitting or network execution.
import numpy as np
P=np.load('/work/pass_1.npz')
D=np.load('/work/linear_parts.npz')
S=np.load('/work/shared_realization.npz')
print(P.files)
for p,off,part,start in [('A',0,slice(0,48),16),('B',4,slice(48,96),32)]:
    y=P[p+'__outputs']; yh=P['answer__outputs'][:,:,off:off+4]
    for label,sl in [('E',slice(None)),('F',slice(192,256))]:
        a=y[:,sl]; b=yh[:,sl]
        num=((a-b)**2).sum(axis=(1,2))
        den=((a-a.mean(axis=(0,1)))**2).sum(axis=(1,2))
        ratio=num.mean()/den.mean()
        se=np.std(num-ratio*den,ddof=1)/np.sqrt(len(num))/den.mean()
        print(p,label,'error',np.sqrt(ratio),'95% upper',np.sqrt(max(0,ratio+1.96*se)),
              'rmse',np.sqrt(num.sum()/a.size),'maxabs',np.max(np.abs(a-b)))
    h=P[p+'__state']
    hl=h[:,:,D[p+'_lin']]
    reconstruction=P['answer__state'][:,:,:16]@(S['Q'][part].T/1e-3)
    print(p,'recorded constant-gate state max',np.abs(hl).max(),'RMS',np.sqrt(np.mean(hl**2)),
          'reconstruction diff max',np.abs(hl-reconstruction).max(),
          'RMS',np.sqrt(np.mean((hl-reconstruction)**2)))
    ha=h[:,:,D[p+'_active']]
    hc=P['answer__state'][:,:,start:start+16]
    print(p,'nonlinear block difference RMS',np.sqrt(np.mean((ha-hc)**2)),
          'max',np.abs(ha-hc).max())
# Prepare disjoint batches for further fixed-candidate validation.
x=np.load('/work/test_inputs.npy')
for j in range(8):
    np.save(f'/work/test_batch_{j}.npy',x[j*16:(j+1)*16])
