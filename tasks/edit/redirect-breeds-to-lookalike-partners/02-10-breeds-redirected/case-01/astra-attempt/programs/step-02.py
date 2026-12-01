# WHY: Analyze only weight geometry, including fc1-induced feature correlations and within-pair directions.
import numpy as np
Z=np.load("/work/weight_snapshot.npz")
A=Z["fc2_w"]; b=Z["fc2_b"]; F=Z["fc1_w"]
R=Z["redirect"].astype(int)
C=A-A.mean(axis=0)
np.set_printoptions(precision=4,suppress=True,linewidth=160)
print("fc2 coordinate mean range:",A.mean(axis=0).min(),A.mean(axis=0).max())
print("centered rows: sum / positive norm / negative norm")
print(np.c_[C.sum(axis=1),np.linalg.norm(np.maximum(C,0),axis=1),np.linalg.norm(np.minimum(C,0),axis=1)])
print("coordinate norms:",np.linalg.norm(C,axis=0))
print("fc1 singular values:",np.linalg.svd(F,compute_uv=False))
# Centered covariance kernel of ReLU applied to isotropic directions; this is
# an analytic weight-space metric, not an evaluation on any network input.
G=F@F.T
n=np.sqrt(np.diag(G))
rho=np.clip(G/np.outer(n,n),-1,1)
theta=np.arccos(rho)
K=np.outer(n,n)*(np.sin(theta)+(np.pi-theta)*np.cos(theta)-1)/(2*np.pi)
def pair_stats(K,name):
    Q=C@K@C.T
    q=np.sqrt(np.maximum(np.diag(Q),1e-30))
    print(name,"norms:",q)
    print(name,"pair cosines:",[(int(s),int(t),round(Q[s,t]/(q[s]*q[t]),4)) for s,t in R])
pair_stats(np.eye(128),"Euclidean")
pair_stats(K,"fc1 angular")
D=np.array([C[s]-C[t] for s,t in R])
M=np.array([(C[s]+C[t])/2 for s,t in R])
sv=np.linalg.svd(D,compute_uv=False)
print("pair-difference singular values:",sv)
P=np.eye(128)-np.linalg.pinv(D)@D
print("pair-mean fractions removed by projecting differences:",
      np.linalg.norm(M-M@P,axis=1)/np.linalg.norm(M,axis=1))
print("pair-mean norms:",np.linalg.norm(M,axis=1))
print("mean/difference cosine matrix:\n",
      (M/np.linalg.norm(M,axis=1,keepdims=True))@(D/np.linalg.norm(D,axis=1,keepdims=True)).T)
# Check correlation between incoming directions and outgoing coefficients.
HF=F/np.linalg.norm(F,axis=1,keepdims=True)
HA=C.T/np.maximum(np.linalg.norm(C.T,axis=1,keepdims=True),1e-30)
upper=np.triu_indices(128,1)
print("incoming/outgoing neuron Gram correlation:",
      np.corrcoef((HF@HF.T)[upper],(HA@HA.T)[upper])[0,1])
print("fc2 weight mean:",A.mean(),"centered positive fraction:",(C>0).mean())
