# WHY: Estimate artifact persistence and clean-series roughness from unlabelled recordings,
# and inspect input covariance summaries to choose a noise-suppression scale analytically.
import numpy as np
x=np.load('/work/fewshot_x.npy')
d=np.load('/work/device_statistics.npz')
v=float(d['fill_bpm']); p=float(d['dropout_probability'])
hr=np.rint(15*x[:,:48]+70)
mask=(hr==v)
prev=mask[:,:-1]
ntrans=(prev & mask[:,1:]).sum()
pvv=ntrans/prev.sum()
hold=max(0,(pvv-p)/(1-p))
print("fill -> fill probability",pvv,"inferred hold persistence",hold)
valid=(~mask[:,:-2])&(~mask[:,1:-1])&(~mask[:,2:])
dd=(hr[:,2:]-2*hr[:,1:-1]+hr[:,:-2])[valid]
print("clean second-difference count/mean/variance",len(dd),dd.mean(),dd.var())
good=~mask
signal_second_moment=np.mean((hr[good]-v)**2)
noisevar=p/(1-p)*signal_second_moment
print("unbiased measurement-noise variance bpm^2",noisevar)
print("including persistence",noisevar*(1+hold)/(1-hold))
print("roughness/noise fourth-root length scale",(noisevar/max(dd.var()-.5,.5))**.25)
pvec=np.full(48,p); pvec[0]=0.
A=1/(1-pvec)
z=(hr-pvec[None,:]*v)*A[None,:]
from scipy.fft import dct
c=dct(z,type=2,axis=1,norm='ortho')
print("HR DCT centered mean square first 16 modes",np.round(c.var(0)[:16],2))
print("HR DCT mean square modes 1..16",np.round(np.mean(c[:,1:17]**2,axis=0),2))
print("steps cap fraction",np.mean(np.expm1(3*x[:,48:])>143.5))
print("global input HR observed/corrected mean",hr.mean(),z.mean())
np.savez('/work/noise_statistics.npz',noise_variance=noisevar,
    persistence=hold,curvature_variance=dd.var())
