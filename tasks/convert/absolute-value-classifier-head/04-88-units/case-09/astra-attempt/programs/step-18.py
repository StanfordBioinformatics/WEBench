# WHY: Summarize only recorded EXECUTE outputs and inspect submission metadata; no network evaluations or fitting.
import numpy as np, hashlib
ys=[]; yt=[]
for k in range(1,13):
    p=np.load(f"/work/pass_{k}.npz")
    ys.append(p["source__outputs"])
    yt.append(p["answer__outputs"])
ys=np.vstack(ys); yt=np.vstack(yt)
N=2.407997738145731
v=np.mean((ys-yt)**2,axis=1)
n=len(v); z=1.96
rms=np.sqrt(v.mean())/N
rms_upper=np.sqrt(v.mean()+z*v.std(ddof=1)/np.sqrt(n))/N
agree=int(np.sum(ys.argmax(1)==yt.argmax(1)))
tails=int(np.sum(np.sqrt(v)/N>.1))
def wilson(k,n):
    p=k/n
    mid=(p+z*z/(2*n))/(1+z*z/n)
    rad=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return mid-rad,mid+rad
print("distinct validation vectors:",n)
print("relative RMS:",rms)
print("relative RMS 95% upper estimate:",rms_upper)
print("maximum relative vector error:",np.sqrt(v.max())/N)
print("argmax agreement:",agree,"/",n,"Wilson interval:",wilson(agree,n))
print("tail events:",tails,"/",n,"Wilson interval:",wilson(tails,n))
p=np.load("/work/answer.npz")
assert set(p.files)=={"V","d","C","e"}
for key,shape in [("V",(88,128)),("d",(88,)),("C",(12,88)),("e",(12,))]:
    a=p[key]
    assert a.shape==shape and a.dtype==np.float64 and np.isfinite(a).all() and np.max(np.abs(a))<=1e12
    print(key,a.shape,a.dtype)
print("SHA256:",hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())
