# WHY: Finalize the weight-only repair with a damped, held-out-weight-validated reciprocity correction and verify tensor integrity.
import numpy as np,json
from scipy.fft import dct
z=np.load("/work/weights.npz");jv=np.load("/work/joint_anchor_validation.npz")
rv=np.load("/work/reciprocity_validation.npz");mv=np.load("/work/modular_validation.npz")
sv=np.load("/work/smoothing_validation.npz");answer=np.load("/work/answer.npz")
B=z["W2"];good=jv["good"];lost=z["lost_units"].astype(int);K=sv["K"]
A=z["W1"];D=np.c_[dct(A[:,:48],norm="ortho",axis=1)[:,1:3],
                  dct(A[:,48:],norm="ortho",axis=1)[:,1:3]]
QT,_=np.linalg.qr(np.c_[mv["QA"],D])
options={"summary_protected":rv["basis"],
         "summary_and_temporal_protected":rv["basis"]@(np.eye(320)-QT@QT.T)}
records=[];details={}
residual=B[good]-jv["pred"]
for name,V in options.items():
    coeff=[]
    for k,j in enumerate(good):
        mask=good!=j
        xx=V[good[mask]].ravel();yy=residual[mask].ravel()
        coeff.append(xx@yy/(xx@xx+1e-30))
    coeff=np.array(coeff)
    for damping in [.5,.75,1]:
        cv=jv["pred"]+damping*coeff[:,None]*V[good]
        err=cv-B[good]
        mse=np.sum(err**2)/np.sum(B[good]**2)
        kmse=np.sum((err@K)*err)/np.sum((B[good]@K)*B[good])
        print(name,"damping",damping,"coefficient error",mse,"kernel error",kmse,
              "coefficient range",float(coeff.min()),float(coeff.max()))
        if damping==.75:
            records.append((mse,kmse,name))
            details[name]=(V,cv)
# Use 0.75 damping; select the protected subspace by coefficient error only.
best=min(records);V,cv=details[best[2]]
x=V[good].ravel();y=residual.ravel()
beta=x@y/(x@x+1e-30)
rows=jv["final"]+.75*beta*V[lost]
bias=answer["b2_rows"].copy()
rows=np.asarray(rows,dtype=np.float64);bias=np.asarray(bias,dtype=np.float64)
assert rows.shape==(4,320) and bias.shape==(4,)
assert np.isfinite(rows).all() and np.isfinite(bias).all()
np.savez("/work/answer.npz",W2_rows=rows,b2_rows=bias)
# Confirm that assembling the candidate would leave all forbidden entries unchanged.
assembled=z["W2"].copy();assembled[lost]=rows
other=np.setdiff1d(np.arange(16),lost)
assert np.array_equal(assembled[other],z["W2"][other])
assembled_bias=z["b2"].copy();assembled_bias[lost]=bias
assert np.array_equal(assembled_bias[other],z["b2"][other])
print("final units",lost)
print("row means",rows.mean(1))
print("row norms",np.linalg.norm(rows,axis=1))
print("biases",bias)
print("max absolute submitted weight",max(np.max(np.abs(rows)),np.max(np.abs(bias))))
print("final weight-check relative error",best[0],"kernel-weighted error",best[1])
print("No network outputs or accuracy measurements were used.")
with open("/work/repair_summary.json","w") as f:
    json.dump({"initialization_seed":803932040,
               "method":"initialization amplification, joint weight anchors, projection gains, damped local weight reciprocity",
               "weight_cv_relative_error":float(best[0]),
               "weight_kernel_cv_relative_error":float(best[1]),
               "bias_cv_rmse":float(np.sqrt(np.mean((np.load('/work/bias_validation.npz')['pred']-z['b2'][good])**2))),
               "behavior_tests_run":False},f,indent=2)
