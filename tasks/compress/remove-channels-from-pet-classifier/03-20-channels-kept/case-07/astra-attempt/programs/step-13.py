# WHY: Analyze padding-dependent affine constants and variance geometry from weights, not from specific inputs.
import numpy as np
from scipy.special import ndtr
D=np.load("/work/source_weights.npz"); Z=np.load("/work/analysis_weights.npz")
sig5=np.abs(D["bn5_gamma"].astype(float)); beta5=D["bn5_beta"].astype(float)
t5=beta5/sig5
m5=sig5*np.exp(-t5*t5/2)/np.sqrt(2*np.pi)+beta5*ndtr(t5)
A=Z["A"].reshape(128,128,7)
mask=np.array([[float(0<=r+t-3<8) for t in range(7)] for r in range(8)])
tap_const=np.einsum("ict,c->it",A,m5)
profile=tap_const@mask.T
mean_const=profile.mean(1)
delta=profile-mean_const[:,None]
print("Gaussian coefficient m5 range:",np.percentile(m5,[0,10,50,90,100]))
print("Stored source centering constants beta6-b6 range:",
      np.percentile(Z["mu"]-Z["b"],[0,10,50,90,100]))
print("Weight-projected constants range:",np.percentile(mean_const,[0,10,50,90,100]))
print("Constant agreement correlation and relative error:",
      np.corrcoef(mean_const,Z["mu"]-Z["b"])[0,1],
      np.linalg.norm(mean_const-(Z["mu"]-Z["b"]))/np.linalg.norm(Z["mu"]-Z["b"]))
print("Edge constant RMS in BN6 standard-deviation units:",
      np.percentile(np.sqrt(np.mean(delta**2,axis=1))/Z["sig"],[0,10,50,90,100]))
print("Mean edge shift by row:",np.round(np.mean(delta,axis=0),4))
np.savez("/work/padding_analysis.npz",m5=m5,mask=mask,delta=delta)
