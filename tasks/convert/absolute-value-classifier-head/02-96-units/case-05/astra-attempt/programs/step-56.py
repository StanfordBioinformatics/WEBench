# WHY: Summarize saved EXECUTE measurements and verify the submitted weights without running a network.
import numpy as np, json, hashlib
N=2.821890796522425
src_parts=[np.load(f"/work/pass_{p}.npz")["source__outputs"] for p in range(1,19)]
src_parts += [np.load(f"/work/pass_{p}.npz")["source__outputs"] for p in range(27,51)]
out_parts=[np.load(f"/work/pass_{p}.npz")["partial__outputs"] for p in range(1,5)]
out_parts += [np.load(f"/work/pass_{p}.npz")["partial__outputs"] for p in range(20,27)]
out_parts += [np.load(f"/work/pass_{p}.npz")["partial__outputs"] for p in range(27,50)]
out_parts += [np.load("/work/pass_50.npz")["answer__outputs"]]
src=np.concatenate(src_parts); out=np.concatenate(out_parts)
assert src.shape==out.shape==(320,12)
assert open("/work/answer.npz","rb").read()==open("/work/partial.npz","rb").read()
def wilson(k,n):
    z=1.96; ph=k/n; den=1+z*z/n
    center=(ph+z*z/(2*n))/den
    radius=z*np.sqrt(ph*(1-ph)/n+z*z/(4*n*n))/den
    return [float(center-radius),float(center+radius)]
def summarize(a,b):
    sq=np.mean((a-b)**2,axis=1)
    rel=np.sqrt(sq)/N
    n=len(sq)
    same=int(np.sum(a.argmax(1)==b.argmax(1)))
    tails=int(np.sum(rel>.1))
    return dict(n=n,
                relative_RMS=float(np.sqrt(sq.mean())/N),
                relative_RMS_95_upper=float(np.sqrt(sq.mean()+1.96*sq.std(ddof=1)/np.sqrt(n))/N),
                maximum_relative_error=float(rel.max()),
                error_quantiles=np.quantile(rel,[0,.5,.9,.95,.99,1]).tolist(),
                agreements=same, agreement_Wilson95=wilson(same,n),
                tail_count=tails, tail_Wilson95=wilson(tails,n))
results={"all_320":summarize(src,out),
         "additional_192":summarize(src[128:],out[128:])}
print(json.dumps(results,indent=2))
s=np.load("/work/source_arrays.npz")
t=np.load("/work/answer.npz")
assert set(t.files)=={"V","d","C","e"}
for k,shape in [("V",(96,128)),("d",(96,)),("C",(12,96)),("e",(12,))]:
    assert t[k].shape==shape and t[k].dtype==np.float64
    assert np.isfinite(t[k]).all() and np.max(np.abs(t[k]))<=1e12
    print(k,shape,t[k].dtype,"maximum magnitude",np.abs(t[k]).max())
V=t["V"][84:]; d=t["d"][84:]
carrier_lower=d+np.maximum(V,0)@s["box_lo"]+np.minimum(V,0)@s["box_hi"]
print("Affine carrier lower bounds over box:",carrier_lower)
assert np.all(carrier_lower>.99999999)
assert np.array_equal(t["C"][:,84:],np.eye(12))
print("SHA256",hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())
with open("/work/verification.json","w") as f:
    json.dump(results,f,indent=2)
