# WHY: Estimate offset consistency and output-tail shifts using weights alone.
import numpy as np
from scipy.stats import trim_mean
D=np.load('/work/original.npz'); E=np.load('/work/moment_analysis.npz')
A=D['fc1_w']; b=D['fc1_b']; B=D['fc2_w']; c=D['fc2_b']
O=np.array([0,1,5,6]); S=np.array([2,3,4,7,8,9]); T=np.array([10,11]); F=np.r_[S,T]
ds=E['ds']; s=A.mean(1)
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print("bias versus inferred mean-offset: corr/slope",
      np.corrcoef(b,ds)[0,1],np.cov(b,ds)[0,1]/np.var(ds,ddof=1))
Q=np.column_stack([np.ones(128),B.T])
cb=np.linalg.lstsq(Q,b,rcond=None)[0]
print("bias-on-B coefficients",cb)
print("Amean-on-B coefficients",E['ca'])
print("bias source/corrected mean/std",b.mean(),b.std(),(b-ds).mean(),(b-ds).std())
for interval in [(.75,.95),(.8,.95),(.85,.98),(.9,.98)]:
    q=np.linspace(*interval,31)
    vals=np.quantile(B,q,axis=1).mean(0)
    reference=vals[O].mean()
    print("positive-tail interval",interval,"reference",reference,"row shifts",reference-vals)
# Compare all output rows after common, positive-tail, and moment corrections.
q=np.linspace(.8,.95,31)
vals=np.quantile(B,q,axis=1).mean(0); ref=vals[O].mean()
shift=np.zeros(12); shift[S]=ref-vals[S]
Bs=B+shift[:,None]
print("S-tail corrected row means",Bs.mean(1))
# Affine target restoration matching unaffected mean and spread, with optional
# removal of its broad Amean-aligned component.
for frac in [0,.5,1]:
    Bt=Bs.copy()
    slopes=E['coef'][:,1]
    Bt[T]-=frac*(slopes[T]-slopes[O].mean())[:,None]*(s-s.mean())[None,:]
    scale=np.mean(B[O].std(1))/Bt[T].std(1)
    Bt[T]=(Bt[T]-Bt[T].mean(1,keepdims=True))*scale[:,None]+B[O].mean()
    print("target broad-removal",frac,"scales",scale,"means",Bt.mean(1))
    print("tail-corrected B with corrected A: path means", (Bt@E['Ac']).mean(1))
np.savez('/work/tail_analysis.npz',shift=shift,cb=cb)
