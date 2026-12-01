# WHY: Build a mechanism-derived affine input correction and fold it exactly into W1,b1.
import numpy as np, json
s=np.load("/work/source.npz")
d=np.load("/work/fewshot.npz")
x=d["x"]
hr=np.rint(70+15*x[:,:48]).astype(int)
r=hr[:,1:]
q=float((np.sum(r==59)-0.5*(np.sum(r==58)+np.sum(r==60)))/r.size)
v=(59.0-70.0)/15.0
ema_delay=float(np.log(0.3/0.1)/(0.3-0.1)-1.0)
lag=4
mean_curve_slope=float((2.20-0.35)/np.log(2.20/0.35))

# Row-normalized Gaussian smoothing, advanced by the mean EMA group delay.
t=np.arange(48,dtype=float)
G=np.exp(-0.5*((t[None,:]-(t[:,None]+ema_delay))/ema_delay)**2)
G/=G.sum(axis=1,keepdims=True)

# The first heart-rate bin is guaranteed not to be dropped.
p=np.full(48,1.0-q); p[0]=1.0
offset=-(1.0-p)*v/p

# Delay the observed step channel by the mean additional device lag.
J=np.zeros((48,48),dtype=np.float64)
for i in range(48):
    J[i,max(0,i-lag)]=1.0

A=np.zeros((96,96),dtype=np.float64)
c=np.zeros(96,dtype=np.float64)
A[:48,:48]=(G/p[None,:])/mean_curve_slope
c[:48]=(G@offset)/mean_curve_slope
A[48:,48:]=1.2*J
out={k:np.array(s[k],dtype=np.float64,copy=True)
     for k in ("W1","b1","W2","b2","W3","b3")}
out["W1"]=s["W1"]@A
out["b1"]=s["b1"]+s["W1"]@c
np.savez("/work/answer.npz",**out)
np.savez("/work/input_correction.npz",A=A,c=c)
design={"dropout_probability":q,"marker_bpm":59.0,
        "ema_delay_and_smoothing_sigma":ema_delay,"step_delay":lag,
        "mean_calibration_slope":mean_curve_slope,"step_contrast":1.2,
        "selection":"fixed before any EXECUTE measurements"}
with open("/work/design.json","w") as f:
    json.dump(design,f,indent=2)
for start in range(0,len(x),8):
    np.save(f"/work/fewshot_{start:02d}.npy",x[start:start+8])
print(json.dumps(design,indent=2))
print("New W1 and b1 norms:",np.linalg.norm(out["W1"]),np.linalg.norm(out["b1"]))
print("Finite tensors:",all(np.isfinite(z).all() for z in out.values()))
print("Unchanged deeper layers:",all(np.array_equal(out[k],s[k]) for k in ("W2","b2","W3","b3")))
