# WHY: Summarize already-returned EXECUTE outputs and hidden values; verify file integrity without running or modifying a network.
import numpy as np, hashlib, json
Ys=[]; Yhs=[]; Hs=[]; Hhs=[]
for p in range(1,51):
    with np.load(f"/work/pass_{p}.npz") as R:
        Ys.append(R["source__outputs"])
        Yhs.append(R["answer__outputs"])
        Hs.append(R["source__hidden"])
        Hhs.append(R["answer__hidden"])
y=np.concatenate(Ys); yh=np.concatenate(Yhs)
h=np.concatenate(Hs); hh=np.concatenate(Hhs)
n=len(y); N=2.6455384546558784; z=1.96
err2=np.mean((yh-y)**2,axis=1)
rel=np.sqrt(err2)/N
agree=np.argmax(y,axis=1)==np.argmax(yh,axis=1)
tail=rel>.1
def wilson(k,n):
    p=k/n
    den=1+z*z/n
    center=(p+z*z/(2*n))/den
    radius=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return float(center-radius),float(center+radius)
digest=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
assert digest=="72505b00292c9e4ed7f485f6b7b90aac4187c7f7ec06f0ec6ebc782ecbe79d4a"
stats=dict(
    vectors=n, execute_passes="1-50", candidate_sha256=digest,
    logit_rms=float(np.sqrt(np.mean(err2))),
    relative_rms=float(np.sqrt(np.mean(err2))/N),
    relative_rms_95_upper=float(np.sqrt(np.mean(err2)+z*np.std(err2,ddof=1)/np.sqrt(n))/N),
    agreements=int(agree.sum()), agreement_wilson95=wilson(int(agree.sum()),n),
    tail_count=int(tail.sum()),tail_wilson95=wilson(int(tail.sum()),n),
    maximum_relative_error=float(rel.max()),
    relative_error_quantiles=np.quantile(rel,[0,.5,.9,.95,.99,1]).tolist()
)
print(json.dumps(stats,indent=2))
J=json.load(open("/work/design.json"))
for key in ("positive_linear","negative_linear"):
    ix=J[key]
    print(key, "indices:",ix)
    print("observed minima:",h[:,ix].min(axis=0))
    print("observed maxima:",h[:,ix].max(axis=0))
    print("negative counts:",(h[:,ix]<0).sum(axis=0))
print("Minimum observed affine-carrier preactivation:",float(hh[:,84:].min()))
with open("/work/verification.json","w") as f: json.dump(stats,f,indent=2)
