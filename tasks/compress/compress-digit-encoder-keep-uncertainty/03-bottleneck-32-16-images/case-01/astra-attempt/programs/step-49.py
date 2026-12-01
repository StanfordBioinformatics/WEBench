# WHY: Select an already-built candidate after comparison, copy it unchanged,
# and summarize its EXECUTE measurements and submission-format properties.
import numpy as np, shutil, json, hashlib
name="shrink_smooth__head_angular"
srcpath="/work/"+name+".npz"
dstpath="/work/answer.npz"
shutil.copyfile(srcpath,dstpath)
with np.load(dstpath) as f:
    assert set(f.files)=={"U","V"}
    U,V=f["U"],f["V"]
    assert U.shape==(128,32) and V.shape==(32,64)
    assert U.dtype==np.float64 and V.dtype==np.float64
    assert np.isfinite(U).all() and np.isfinite(V).all()
    assert max(np.abs(U).max(),np.abs(V).max())<=1e6
    print("Shapes:",U.shape,V.shape,"dtype:",U.dtype,V.dtype)
    print("Maximum factor magnitude:",max(np.abs(U).max(),np.abs(V).max()))
    print("Numerical product rank:",np.linalg.matrix_rank(U@V))
assert open(srcpath,"rb").read()==open(dstpath,"rb").read()
print("Byte-identical to prebuilt candidate; SHA256:",
      hashlib.sha256(open(dstpath,"rb").read()).hexdigest())
measurements=[
    ("cal","/work/cal.npy",1,13),
    ("affine","/work/affine_probes.npy",17,23),
    ("warp","/work/warp_probes.npy",18,24),
    ("row_splice","/work/row_splice_probes.npy",27,28),
    ("col_splice","/work/col_splice_probes.npy",31,32),
    ("thickness","/work/thickness_probes.npy",35,36),
    ("translation","/work/translation_probes.npy",39,40)]
report=[]; probe_K=[]
for label,xpath,pt,ps in measurements:
    X=np.load(xpath)
    t=np.load(f"/work/pass_{pt}.npz")
    s=np.load(f"/work/pass_{ps}.npz")
    T=t["source__outputs"]; S=s[name+"__outputs"]
    lt,ls=T[:,8:],S[:,8:]
    delta=lt-ls
    K=np.sum(np.expm1(delta)-delta+
             (S[:,:8]-T[:,:8])**2*np.exp(-ls),axis=1)/16
    rt=np.sum((X-t["source__decoded"])**2,axis=1)
    rs=np.sum((X-s[name+"__decoded"])**2,axis=1)
    rec=dict(dataset=label,source_pass=pt,candidate_pass=ps,
             mean_K=float(K.mean()),max_K=float(K.max()),
             mean_latent_reconstruction_delta=float((rs-rt).mean()/rt.mean()),
             maximum_logvar_change=float(np.max(np.abs(lt-ls))))
    report.append(rec)
    print(rec)
    if label!="cal": probe_K.append(K)
probe_K=np.concatenate(probe_K)
print("96 synthetic probes: mean K",probe_K.mean(),"maximum K",probe_K.max(),
      "descriptive q95",np.quantile(probe_K,.95))
json.dump({"candidate":name,"measurements":report,
           "note":"Synthetic probes are not independent hidden digit samples; sampled reconstruction gate was not measured."},
          open("/work/submission_report.json","w"),indent=2)
