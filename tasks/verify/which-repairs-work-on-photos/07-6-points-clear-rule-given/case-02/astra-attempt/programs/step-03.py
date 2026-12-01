# WHY: Inspect bias edits and related update strengths, then compare median deviations in consistent weight units.
import numpy as np
A=np.load("/work/head_analysis.npz")
B1,B2,D1,D2=[A[k] for k in ("B1","B2","D1","D2")]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print("Source output biases:",B2[:,-1])
print("Output-bias changes by candidate:\n",D2[:,:,-1])
print("Output-bias changes after removing common-logit shifts:\n",
      D2[:,:,-1]-D2[:,:,-1].mean(axis=1,keepdims=True))
print("Related edit scalings: target, reference, best scale, residual norm")
for j,k in [(5,0),(9,0),(7,0),(1,8),(2,6)]:
    for name,X in [("D1w",D1[:,:,:-1]),("D1b",D1[:,:,-1]),
                   ("D2w",D2[:,:,:-1]),("D2b",D2[:,:,-1])]:
        scale=np.sum(X[j]*X[k])/np.sum(X[k]**2)
        residual=np.linalg.norm(X[j]-scale*X[k])
        print(j,k,name,round(float(scale),6),round(float(residual),6))
mu=D1[:,:,:-1].mean(axis=2)
features=[mu*np.sqrt(128),D2[:,:,:-1].reshape(10,-1),D1[:,:,-1],D2[:,:,-1]]
d=np.column_stack([np.linalg.norm(X-np.median(X,axis=0),axis=1) for X in features])
score=np.linalg.norm(d,axis=1)
order=np.argsort(score)
print("Component median deviations [fc1 mean as constant matrix, fc2 weights, fc1 biases, fc2 biases]:\n",d)
print("Combined L2 scores:",score)
print("Sorted candidates:",order)
print("Eligible gaps after 3..7:",[(k,float(score[order[k]]-score[order[k-1]])) for k in range(3,8)])
print("Source fc1 row-mean quantiles:",np.quantile(B1[:,:-1].mean(axis=1),[0,.25,.5,.75,1]))
print("Candidate fc1 step mean and range:")
for j in range(10):
    print(j,np.quantile(mu[j],[0,.25,.5,.75,1]))
