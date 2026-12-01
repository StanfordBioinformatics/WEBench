# WHY: Final audit of unchanged prebuilt candidates and EXECUTE measurements; no network evaluation or weight fitting.
import numpy as np, json, shutil, hashlib
N=2.4444730404703066
base=np.load("/work/selected_comparison128.npz")
def read(p,key):
    return np.load(f"/work/pass_{p}.npz")[key]
Y=np.vstack([base["source"]]+[read(p,"source__outputs") for p in range(34,47)])
P=np.vstack([base["candidate"]]+[read(p,"answer__outputs") for p in range(34,47)])
D=np.load("/work/comparison128.npz")
P11=np.vstack([D["r11"]]+[read(p,"candidate_r11__outputs") for p in range(47,51)])
def wilson(k,n):
    z=1.96; p=k/n; den=1+z*z/n
    center=(p+z*z/(2*n))/den
    delta=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return [float(center-delta),float(center+delta)]
def stats(y,p):
    q=np.mean((y-p)**2,axis=1); rel=np.sqrt(q)/N; n=len(q)
    mismatch=int(np.count_nonzero(y.argmax(1)!=p.argmax(1)))
    tail=int(np.count_nonzero(rel>.1))
    return {"n":n,"relative_RMS":float(np.sqrt(q.mean())/N),
            "RMS_95_upper":float(np.sqrt(q.mean()+1.96*q.std(ddof=1)/np.sqrt(n))/N),
            "class_disagreements":mismatch,"class_agreement":1-mismatch/n,
            "agreement_Wilson":wilson(n-mismatch,n),
            "tail_events":tail,"tail_Wilson":wilson(tail,n),
            "max_relative_error":float(rel.max())}
print("Common 192, rank 10:",stats(Y[:192],P[:192]))
print("Common 192, rank 11:",stats(Y[:192],P11))
report=stats(Y,P)
print("Final rank 10, all measurements:",report)
shutil.copyfile("/work/candidate_r10.npz","/work/answer.npz")
Z=np.load("/work/answer.npz")
assert set(Z.files)=={"V","d","C","e"}
for k,shape in {"V":(88,128),"d":(88,),"C":(12,88),"e":(12,)}.items():
    assert Z[k].shape==shape and Z[k].dtype==np.float64
    assert np.isfinite(Z[k]).all() and np.max(np.abs(Z[k]))<=1e12
    print(k,Z[k].shape,str(Z[k].dtype),"maximum magnitude",float(np.max(np.abs(Z[k]))))
print("Unchanged candidate:",all(np.array_equal(Z[k],np.load("/work/candidate_r10.npz")[k]) for k in Z.files))
sha=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
print("SHA256",sha)
with open("/work/final_audit.json","w") as f:
    json.dump({"design":"78 merged absolute hinges plus 10 box-positive affine units",
               "candidate":"candidate_r10.npz","measurements":report,"sha256":sha},f,indent=2)
