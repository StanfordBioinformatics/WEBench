# WHY: Derive and write an analytic sensor correction using raw moments and the stated device law, not labels or network behavior.
import numpy as np, json, hashlib
from scipy.ndimage import uniform_filter1d
src={k:np.array(v,copy=True) for k,v in np.load("/work/source_copy.npz").items()}
x=np.load("/work/fewshot_x.npy")
n=48
hr=15*x[:,:n]+70
steps=np.rint(np.expm1(3*x[:,n:])).astype(int)

# Conservative moment correction toward the encoding's 70 bpm / 15 bpm scale.
# Half correction acknowledges that those are encoding constants, not known source moments.
mu=float(hr.mean()); sd=float(hr.std())
a_hr=0.5+0.5*15/sd
b_hr=0.5*(70-mu)/sd

# Integer step counts: a run of consecutive positive reported counts constrains gain.
positive=np.unique(steps[(steps>0)&(steps<steps.max())])
runs=np.split(positive,np.where(np.diff(positive)!=1)[0]+1)
longest=max(runs,key=len)
run_length=len(longest)
gain_upper=min(2.0,run_length/(run_length-2)) if run_length>2 else 2.0
gain_nominal=np.sqrt(0.5*gain_upper) # log-uniform prior, restricted by integer support
positive_log=np.log1p(steps[steps>0])
anchor=float(np.expm1(positive_log.mean()))
a_steps=float(np.log1p(anchor/gain_nominal+7.5)/np.log1p(anchor))

# Reflecting extension avoids circular discontinuities at the window boundaries.
E=np.vstack([np.eye(n),np.eye(n)[::-1]])
m=2*n
freq=2*np.pi*np.fft.fftfreq(m)
z=np.exp(-1j*freq)
centered=hr-hr.mean(1,keepdims=True)
spectrum=np.mean(np.abs(np.fft.fft(centered@E.T,axis=1,norm="ortho"))**2,axis=0)
spectrum=uniform_filter1d(spectrum,size=5,mode="wrap")

# Hold-fill noise follows from the Bernoulli hold mechanism:
# innovation variance is q times observed increment variance.
q=0.3
increment_var=float(np.mean(np.diff(hr,axis=1)**2))
noise=q*increment_var/np.abs(1-q*z)**2+1/12
reliability=np.clip(1-noise/np.maximum(spectrum,1e-12),0,1)
reliability[0]=1

# Expected inverse coefficients under the stated alpha and q priors.
tau_ema=np.log(0.3/0.1)/(0.3-0.1)-1
tau_hold=np.log(0.8/0.6)/(0.4-0.2)-1
inverse=(1+tau_ema*(1-z))*(1+tau_hold*(1-z))
advance=sum(np.exp(1j*freq*lag) for lag in range(2,7))/5
transfer=inverse*advance*reliability
transfer[0]=1

# This operates on basis matrices, not on examples or network activations.
T=np.fft.ifft(transfer[:,None]*np.fft.fft(E,axis=0),axis=0).real[:n]
assert np.allclose(T@np.ones(n),np.ones(n),atol=1e-10)

A=np.zeros((96,96))
A[:n,:n]=a_hr*T
A[n:,n:]=a_steps*np.eye(n)
shift=np.r_[np.full(n,b_hr),np.zeros(n)]
out={k:v.copy() for k,v in src.items()}
out["W1"]=src["W1"]@A
out["b1"]=src["b1"]+src["W1"]@shift
np.savez("/work/answer.npz",**{k:np.asarray(v,dtype=np.float64) for k,v in out.items()})

# Freeze the design before any output evaluation.
digest=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
details=dict(hr_mean=mu,hr_sd=sd,hr_scale=a_hr,hr_encoded_shift=b_hr,
             step_gain_upper=gain_upper,step_gain_nominal=gain_nominal,
             step_anchor=anchor,step_encoded_scale=a_steps,
             tau_ema=float(tau_ema),tau_hold=float(tau_hold),
             increment_variance=increment_var,sha256=digest)
with open("/work/design.json","w") as f: json.dump(details,f,indent=2)
np.save("/work/physical_inverse.npy",T)
for start in range(0,50,8):
    np.save(f"/work/diagnostic_{start}.npy",x[start:start+8])
C=np.cov(hr,rowvar=False,bias=True)
P=np.eye(n)-np.ones((n,n))/n
print(json.dumps(details,indent=2))
print("constant-preservation error",np.max(np.abs(T.sum(1)-1)))
print("inverse singular values",np.round(np.linalg.svd(T,compute_uv=False)[[0,1,2,5,10,20,30,47]],3))
print("within-window variance before/after physical inverse",
      np.trace(P@C@P)/n, np.trace(P@T@C@T.T@P)/n)
print("longest consecutive positive step run",longest[0],longest[-1])
print("Saved and frozen /work/answer.npz.")
