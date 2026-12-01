# WHY: Audit the submission and summarize existing EXECUTE results; no network execution or weight fitting.
import numpy as np, json, hashlib
N=2.6455384546558784
manifest=json.load(open("/work/candidates.json"))
path="/work/answer.npz"
sha=hashlib.sha256(open(path,"rb").read()).hexdigest()
assert sha==manifest["D"]["sha256"]
z=np.load(path)
assert set(z.files)=={"V","d","C","e"}
shapes={"V":(88,128),"d":(88,),"C":(12,88),"e":(12,)}
for k in shapes:
    assert z[k].shape==shapes[k] and z[k].dtype==np.float64
    assert np.isfinite(z[k]).all() and np.max(np.abs(z[k]))<=1e12
lo=np.asarray(W["box_lo"]); hi=np.asarray(W["box_hi"])
V=z["V"]; d=z["d"]
lb=np.maximum(V[-12:],0)@lo+np.minimum(V[-12:],0)@hi+d[-12:]
print("Affine-encoding units' certified minimum preactivation:",lb)
base=np.load("/work/comparison80.npz")
ys=[base["source"]]; ps=[base["D"]]
newys=[]; newps=[]
for p in range(17,51):
    r=np.load(f"/work/pass_{p}.npz")
    newys.append(r["source__outputs"]); newps.append(r["answer__outputs"])
ys+=newys; ps+=newps
def wilson(k,n):
    zz=1.96**2; p=k/n
    center=(p+zz/(2*n))/(1+zz/n)
    radius=1.96*np.sqrt(p*(1-p)/n+zz/(4*n*n))/(1+zz/n)
    return [float(center-radius),float(center+radius)]
def measure(y,yp):
    sq=np.mean((yp-y)**2,axis=1); n=len(sq)
    same=int(np.sum(y.argmax(1)==yp.argmax(1)))
    tail=int(np.sum(np.sqrt(sq)/N>0.1))
    return dict(n=n,relative_rms=float(np.sqrt(sq.mean())/N),
        relative_rms_upper=float(np.sqrt(sq.mean()+1.96*sq.std(ddof=1)/np.sqrt(n))/N),
        class_agreement_count=same,class_agreement_fraction=same/n,
        class_agreement_wilson=wilson(same,n),tail_count=tail,tail_wilson=wilson(tail,n),
        maximum_relative_error=float(np.sqrt(sq.max())/N),
        relative_error_quantiles=np.quantile(np.sqrt(sq)/N,[.5,.9,.95,.99,1]).tolist())
allmetrics=measure(np.vstack(ys),np.vstack(ps))
newmetrics=measure(np.vstack(newys),np.vstack(newps))
report=dict(candidate="D",sha256=sha,all_evaluated=allmetrics,
            post_selection_passes_17_through_50=newmetrics,
            max_abs_weight=float(max(np.max(np.abs(z[k])) for k in z.files)))
print(json.dumps(report,indent=2))
json.dump(report,open("/work/final_audit.json","w"),indent=2)
print("Submission unchanged; all schema, finiteness, and magnitude assertions passed.")
