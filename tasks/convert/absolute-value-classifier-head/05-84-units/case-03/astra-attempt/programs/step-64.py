# WHY: Report final statistics from EXECUTE outputs and validate saved tensor properties without running a network.
import numpy as np, hashlib
N=2.6455384546558784
z=np.load("/work/comparison133.npz")
ys=[z["source"]]; hs=[z["moment_mass"]]
for p in range(43,51):
    f=np.load(f"/work/pass_{p}.npz")
    ys.append(f["source__outputs"]); hs.append(f["answer__outputs"])
y=np.concatenate(ys); h=np.concatenate(hs)
r=np.mean((h-y)**2,axis=1); n=len(r)
def wilson(k,n):
    zz=1.96; p=k/n; den=1+zz*zz/n
    mid=(p+zz*zz/(2*n))/den
    half=zz*np.sqrt(p*(1-p)/n+zz*zz/(4*n*n))/den
    return max(0.,mid-half),min(1.,mid+half)
agree=int(np.sum(h.argmax(1)==y.argmax(1)))
tail=int(np.sum(r>(.1*N)**2))
print("FINAL EVALUATION: passes 34-42 and 43-50, source outputs cached from earlier passes")
print("n",n,"relative RMS",np.sqrt(r.mean())/N)
print("95% RMS upper",np.sqrt(r.mean()+1.96*r.std(ddof=1)/np.sqrt(n))/N)
print("agreement",agree,n,"Wilson interval",wilson(agree,n))
print("tail events",tail,"Wilson interval",wilson(tail,n))
print("max e/N",np.sqrt(r.max())/N)
print("fresh 64-vector disagreements",int(np.sum(h[-64:].argmax(1)!=y[-64:].argmax(1))))
a=np.load("/work/answer.npz"); ref=np.load("/work/moment_mass.npz")
required={"V":(84,128),"d":(84,),"C":(12,84),"e":(12,)}
assert set(a.files)==set(required)
for key,shape in required.items():
    assert a[key].shape==shape and a[key].dtype==np.float64
    assert np.isfinite(a[key]).all() and np.max(abs(a[key]))<=1e12
    assert np.array_equal(a[key],ref[key])
    print(key,shape,"max_abs",float(np.max(abs(a[key]))))
box=np.load("/work/source_arrays.npz")
v=a["V"][72:]; dd=a["d"][72:]
lower=np.maximum(v,0)@box["lo"]+np.minimum(v,0)@box["hi"]+dd
print("affine carrier whole-box lower bound",float(lower.min()))
print("sha256",hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())
