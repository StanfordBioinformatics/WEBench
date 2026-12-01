# WHY: Analyze singular directions and weight-only residuals; no activations or inputs are used.
import numpy as np
z=np.load("/work/weights.npz"); A=z["fc1_w"]; B=z["fc2_w"]
U,s,Vt=np.linalg.svd(A,full_matrices=False)
print("fc1 singular values",np.round(s,4))
print("fc2 singular values",np.round(np.linalg.svd(B,compute_uv=False),4))
print("fc1 left singular vectors: component, singular value, constant overlap, fc2 projections")
for j in range(20):
    print(j,round(s[j],4),round(U[:,j].sum()/np.sqrt(128),4),
          np.round(B@U[:,j],4))
print("fc2 means after removing top k left singular directions of fc1")
for k in [0,1,2,3,4,6,8,10,12,16,20,24,32,48,64,80,96]:
    R=B-(B@U[:,:k])@U[:,:k].T
    u=np.ones(128)-U[:,:k]@(U[:,:k].T@np.ones(128))
    # Coefficients along the residual of the constant weight-space direction.
    print(k, "remaining constant norm",round(np.linalg.norm(u),4),
          "offset",np.round(R@u/(u@u),5),
          "rms",np.round(np.sqrt(np.mean(R**2,axis=1)),4))
print("fc2 location correcting for negative-tail asymmetry")
for t in [.02,.04,.06,.08]:
    # Mean excess negative magnitude is a weight-shape statistic.
    neg=np.maximum(-B-t,0).mean(1)
    print(t, "negative tail",np.round(neg,5), "mean+tail",np.round(B.mean(1)+neg,5))
np.savez("/work/head_svd.npz",U=U,s=s,Vt=Vt)
