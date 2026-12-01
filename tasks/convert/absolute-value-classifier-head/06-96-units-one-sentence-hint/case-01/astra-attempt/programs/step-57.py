# WHY: Summarize saved EXECUTE measurements and verify submission integrity without running networks.
import runpy, numpy as np, hashlib
runpy.run_path("/work/summarize_validation.py")
a="/work/answer.npz"; p="/work/keep_positive.npz"
digest=lambda f: hashlib.sha256(open(f,"rb").read()).hexdigest()
print("Submission unchanged from constructed keep_positive:",digest(a)==digest(p))
print("SHA256:",digest(a))
z=np.load(a)
expected={"V":(96,128),"d":(96,),"C":(12,96),"e":(12,)}
assert set(z.files)==set(expected)
for k,shape in expected.items():
    assert z[k].shape==shape and z[k].dtype==np.float64
    assert np.isfinite(z[k]).all() and np.max(np.abs(z[k]))<=1e12
    print(k,z[k].shape,str(z[k].dtype),"maximum magnitude",float(np.max(np.abs(z[k]))))
err=np.load("/work/validation_errors.npz")
print("Relative error quantiles:",np.quantile(np.sqrt(err["e2"])/2.722005621256529,[0,.5,.9,.95,.99,1]))
