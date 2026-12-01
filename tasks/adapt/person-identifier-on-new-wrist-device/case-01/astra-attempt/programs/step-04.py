# WHY: Fold a declared analytic sensor correction into W1 and b1; no network evaluation, label fitting, or behavior-scored search.
import numpy as np
from scipy.ndimage import gaussian_filter1d
z=np.load("/work/source_copy.npz")
x=np.load("/work/fewshot_x.npy")
hr=np.rint(15*x[:,:48]+70).astype(int)

# Identify the constant-fill artifact from its histogram.
values,counts=np.unique(hr[:,1:],return_counts=True)
v=int(values[np.argmax(counts)])
n=hr[:,1:].size
mode_count=np.sum(hr[:,1:]==v)
neighbor_count=.5*(np.sum(hr[:,1:]==v-1)+np.sum(hr[:,1:]==v+1))
q=float(np.clip((mode_count-neighbor_count)/n,.2,.4))
p=np.full(48,1-q)
p[0]=1.0                         # First reported bin is never dropped.
c=(v-70)/15
offset=-(1-p)*c/p

# Prior mean of 1/alpha for alpha uniform on [0.1,0.3].
a=np.log(.3/.1)/(.3-.1)
# This Gaussian bandwidth prevents the EMA inverse from amplifying
# Fourier magnitudes in the infinite-sequence interior.
sigma=np.sqrt(a*(a-1))
H=gaussian_filter1d(np.eye(48),sigma=sigma,axis=0,mode="reflect",truncate=4.0)
D=np.zeros((48,48))
for t in range(1,48):
    D[t,t]=a
    D[t,t-1]=1-a
# Linear extrapolation for the unknown predecessor at the left boundary.
D[0,0]=2-a
D[0,1]=a-1
F=D@H
hr_scale=np.log(2.20/.35)/(2.20-.35)  # Inverse prior mean forward slope.
Ahr=hr_scale*F@np.diag(1/p)
dhr=hr_scale*F@offset

# Average the five possible step lags, with reflecting boundary extension.
S=np.zeros((48,48))
for t in range(48):
    for lag in range(2,7):
        j=t-lag
        if j<0:
            j=-j-1
        S[t,j]+=.2
step_scale=1.2                    # Fixed conservative threshold/cap compensation.
A=np.zeros((96,96))
A[:48,:48]=Ahr
A[48:,48:]=step_scale*S
d=np.zeros(96)
d[:48]=dhr

out={k:z[k].copy() for k in z.files}
out["W1"]=z["W1"]@A
out["b1"]=z["b1"]+z["W1"]@d
out={k:np.asarray(vv,dtype=np.float64) for k,vv in out.items()}
np.savez("/work/answer.npz",**out)
np.savez("/work/sensor_transform.npz",A=A,d=d,q=q,fill_bpm=v,
         inverse_alpha=a,sigma=sigma,hr_scale=hr_scale,step_scale=step_scale)
print("Fill bpm, q:",v,q)
print("Inverse-alpha coefficient, smoothing sigma:",a,sigma)
print("Calibration slope correction:",hr_scale)
print("Filter constant-preservation error:",np.max(np.abs(F.sum(1)-1)))
print("Filter row L2 norms:",np.percentile(np.linalg.norm(F,axis=1),[0,25,50,75,100]))
print("Step lag filter constant-preservation error:",np.max(np.abs(S.sum(1)-1)))
print("Tensor finiteness:",{k:bool(np.isfinite(vv).all()) for k,vv in out.items()})
print("Saved /work/answer.npz")
