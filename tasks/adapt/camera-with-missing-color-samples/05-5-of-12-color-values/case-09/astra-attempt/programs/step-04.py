# WHY: Construct the analytic camera adapter and variance recalibration from weights alone, and save the submission.
import numpy as np
import json
S=np.load("/work/camera_inverse.npz")
A=np.asarray(W["conv1_w"]).reshape(96,12)
C,mu,M,L,d,active=[S[k] for k in ["C","mu","M","L","d","active"]]
v=np.asarray(W["bn1_var"])
B=A@L
offset=A@(mu-L@(M@mu+d))
adapted=np.zeros_like(A)
adapted[:,active]=B
retained=np.einsum("oi,ij,oj->o",B,M@C@M.T,B)
original=np.einsum("oi,ij,oj->o",A,C,A)
r=retained/original
eps=1e-5
new_var=(v+eps)*r-eps
assert np.min(new_var)>0

answer={k:np.array(value,dtype=np.float64,copy=True) for k,value in W.items() if k!="cam_resp"}
answer["conv1_w"]=adapted.reshape(96,3,2,2)
answer["bn1_mean"]=np.asarray(W["bn1_mean"])-offset
answer["bn1_var"]=new_var
np.savez("/work/answer.npz",**answer)

# This reference is used only to verify the folding identity in EXECUTE.
# It runs the original conv1 on explicitly reconstructed RGB inputs,
# with the same variance recalibration as the submitted network.
reference={k:np.array(value,dtype=np.float64,copy=True) for k,value in W.items() if k!="cam_resp"}
reference["bn1_var"]=new_var.copy()
np.savez("/work/folding_reference.npz",**reference)

assert len(answer)==35
for k,value in answer.items():
    assert value.dtype==np.float64 and value.shape==np.asarray(W[k]).shape
    assert np.isfinite(value).all() and np.max(np.abs(value))<=1e6
    if k.endswith("_var"):
        assert np.min(value)>=0
print("Changed arrays:",[k for k in answer if not np.array_equal(answer[k],W[k])])
print("BN1 relative gain range:",np.min(r**-0.5),np.max(r**-0.5))
print("BN1 variance range:",new_var.min(),new_var.max())
print("Maximum submitted magnitude:",max(np.max(np.abs(x)) for x in answer.values()))
print("Pixel variance retained:",1-np.trace(S["E"])/np.trace(C))

# Correct diagonal-only spatial-mode diagnostic; the previous diagnostic
# inadvertently summed cross-colour covariances as well.
H=np.load("/work/moment_analysis.npz")["H"]
mode_E=np.einsum("csdt,ms,mt->mcd",S["E"].reshape(3,4,3,4),H,H)
print("Posterior spatial-mode RGB variances:",np.diagonal(mode_E,axis1=1,axis2=2))
with open("/work/design.json","w") as f:
    json.dump({
        "design":"local covariance-weighted inverse; affine offset folded into bn1_mean; bn1 marginal variance recalibration",
        "changed_arrays":["conv1_w","bn1_mean","bn1_var"],
        "behavioral_tuning":False,
        "pixel_variance_retained":float(1-np.trace(S["E"])/np.trace(C))
    },f,indent=2)
