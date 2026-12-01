# WHY: Measure relations among output-weight norms and common weight directions to assess whether a geometric correction is justified.
import numpy as np
A = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
C = A-A.mean(axis=0)
r2 = np.sum(C*C,axis=1)
F = np.asarray(W["fc1_w"])
directions = {
    "constant": np.ones(128)/np.sqrt(128),
    "head_column_mean": A.mean(axis=0)/np.linalg.norm(A.mean(axis=0)),
    "fc1_row_sum": F.sum(axis=1)/np.linalg.norm(F.sum(axis=1)),
}
np.set_printoptions(precision=5,linewidth=170,suppress=True)
for name,v in directions.items():
    dot = C@v
    coef = np.linalg.lstsq(np.stack([dot,np.ones(20)],axis=1),r2,rcond=None)[0]
    resid=r2-coef[0]*dot-coef[1]
    print(name, "correlation with squared row norm", np.corrcoef(dot,r2)[0,1],
          "slope/intercept",coef,"residual std",resid.std())
print("Raw head norm range:",np.linalg.norm(A,axis=1))
print("Norm of common head row:",np.linalg.norm(A.mean(axis=0)))
print("Head common row percentiles:",np.quantile(A.mean(axis=0),[0,.1,.25,.5,.75,.9,1]))
U,s,Vt=np.linalg.svd(F,full_matrices=False)
print("Squared centered-head energy captured by leading fc1 left singular directions:")
for k in [5,10,15,20,30,40,60]:
    print(k,np.linalg.norm(C@U[:,:k])**2/np.linalg.norm(C)**2)
print("Head bias std:",b.std())
