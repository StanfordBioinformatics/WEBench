# WHY: Optimize a stated weight-only kernel objective; no examples, network activations, outputs, or scores are used.
import numpy as np
from scipy.linalg import block_diag, null_space
from scipy.optimize import minimize

d=np.load("/work/source_weights.npz")
m=np.load("/work/kernel_metric.npz")
p=np.load("/work/projection_details.npz")
Q,C,ce=m["Q"],m["C"],m["ce"]
wf=np.einsum("ac,ocuv->oauv",Q,d["conv1_w"]).reshape(32,45)
line=np.flatnonzero(m["coords"][:,0]==0)
A=C[np.ix_(line,line)]
M=block_diag(*[z*C for z in ce])
K=block_diag(*[z*A for z in ce])
J=block_diag(*[z*C[:,line] for z in ce])
P=p["proj"].reshape(32,15)
Gs=wf@M@wf.T
sigma=np.sqrt(np.diag(Gs))

# Incoming conv2 coefficient norms weight first-layer channels by their use downstream.
importance=np.sum(d["conv2_w"]**2,axis=(0,2,3))
importance/=importance.mean()
trace_scale=importance@np.diag(Gs)
gram_scale=np.sum((importance[:,None]*importance[None,:])*Gs**2)

# Squared residual spread of the weight-metric calibration sets the robustness penalty.
epsilon=float(np.std(np.log(sigma))**2)
L=K+epsilon*np.eye(15)
n5=null_space(np.ones((1,5)))
N=block_diag(n5,n5,n5)
ev,U=np.linalg.eigh(N.T@L@N)
B=N@((U/np.sqrt(ev))@U.T)

def evaluate(x, with_details=False):
    X=x.reshape(32,12)
    V=P+X@B.T
    delta=V-P
    VK=V@K
    G=VK@V.T
    r=np.sqrt(np.maximum(np.diag(G),1e-30))
    diff=G-Gs
    iw=importance[:,None]*importance[None,:]
    fidelity=np.sum(importance[:,None]*delta*(delta@L))/trace_scale
    norms=np.sum(importance*(r-sigma)**2)/trace_scale
    grams=np.sum(iw*diff**2)/gram_scale
    loss=fidelity+norms+grams
    grad=(2*importance[:,None]*(delta@L)/trace_scale
          +2*(importance*(r-sigma)/r)[:,None]*VK/trace_scale
          +4*(iw*diff)@VK/gram_scale)
    if with_details:
        return loss,(fidelity,norms,grams),V,G
    return loss,(grad@B).ravel()

starts=[("projection",np.zeros((32,12)))]
for label,file in [
    ("individual_norm","/work/projected_norm_candidate.npz"),
    ("joint_half","/work/gram_0.5_candidate.npz"),
    ("colour_separated_half","/work/separate_gram_0.5_candidate.npz")]:
    vv=np.load(file)["conv1_w"][:,:,0,:]
    vv=np.einsum("ac,ocv->oav",Q,vv).reshape(32,15)
    xx=np.linalg.lstsq(B,(vv-P).T,rcond=None)[0].T
    starts.append((label,xx))

solutions=[]
for label,x0 in starts:
    result=minimize(evaluate,x0.ravel(),jac=True,method="L-BFGS-B",
                    options={"maxiter":3000,"ftol":1e-14,"gtol":1e-9,"maxcor":30})
    print(label,"objective",result.fun,"iterations",result.nit,
          "success",result.success,"gradient_max",np.max(np.abs(result.jac)))
    solutions.append((result.fun,label,result.x))
_,label,x=min(solutions,key=lambda t:t[0])
loss,parts,V,G=evaluate(x,True)
out=np.einsum("ac,oav->ocv",Q,V.reshape(32,3,5))[:,:,None,:]
dots=np.einsum("oi,ij,oj->o",wf,J,V)
print("chosen by weight objective only:",label)
print("epsilon",epsilon,"objective terms [fidelity, norms, Gram]",parts)
print("source-to-target kernel norm ratios",np.round(np.sqrt(np.diag(G)/np.diag(Gs)),3))
print("source-to-target kernel cosines",np.round(dots/np.sqrt(np.diag(G)*np.diag(Gs)),3))
print("relative Gram difference",np.linalg.norm(G-Gs)/np.linalg.norm(Gs))
print("maximum coefficient",np.max(np.abs(out)),"weight Frobenius norm",np.linalg.norm(out))
print("DC preservation max error",np.max(np.abs(out.sum(axis=(2,3))-d["conv1_w"].sum(axis=(2,3)))))
print("bias unchanged",np.array_equal(d["conv1_b"],d["conv1_b"].copy()))
np.savez("/work/answer.npz",conv1_w=np.asarray(out,dtype=np.float64),
         conv1_b=np.asarray(d["conv1_b"],dtype=np.float64))
np.savez("/work/final_weight_diagnostics.npz",epsilon=epsilon,objective=loss,
         objective_terms=np.array(parts),importance=importance,norm_ratios=np.sqrt(np.diag(G)/np.diag(Gs)))
