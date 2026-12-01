# WHY: Write the analytic, moment-preserving camera adaptation.
# This uses only supplied weights, camera responses, and recovered moments.
import numpy as np
d=np.load("/work/moment_analysis.npz")
K,mu,S,M=[d[k] for k in ("K","mu","S","M")]
Q=M@S@M.T
A=np.linalg.solve(Q,M@S).T
L=K@A
v_source=np.einsum("oi,ij,oj->o",K,S,K)
v_projected=np.einsum("oi,ij,oj->o",L,Q,L)
gain=np.sqrt(v_source/v_projected)
camera_offset=2*(M@np.ones(12)-np.ones(4))
camera_mean=M@mu+camera_offset
out={name:np.array(value,dtype=np.float64,copy=True)
     for name,value in W.items() if name!="cam_resp"}
out["conv1_w"]=np.zeros_like(out["conv1_w"])
out["conv1_w"][:,0,:,:]=(gain[:,None]*L).reshape(96,2,2)
out["bn1_mean"]=gain*(L@camera_mean)+W["bn1_mean"]-K@mu
np.savez("/work/answer.npz",**out)

# A reference reparameterization for an optional algebra-only EXECUTE test.
# On the affine reconstructed input, this has the same intended function.
ref={name:np.array(value,dtype=np.float64,copy=True)
     for name,value in W.items() if name!="cam_resp"}
ref["bn1_g"]=W["bn1_g"]*gain
ref["bn1_mean"]=K@mu
ref["bn1_b"]=W["bn1_b"]+W["bn1_g"]*(K@mu-W["bn1_mean"])/np.sqrt(W["bn1_var"]+1e-5)
np.savez("/work/reference.npz",**ref)

# Matrix identities only: no individual image is passed through any layer.
Lnew=gain[:,None]*L
print("Arrays:",len(out))
print("Changed arrays:",
      [name for name in out if not np.array_equal(out[name],W[name])])
print("Gain range:",gain.min(),gain.max())
print("Mean-identity maximum residual:",
      np.max(np.abs((Lnew@camera_mean-out["bn1_mean"])-(K@mu-W["bn1_mean"]))))
print("Variance-identity maximum relative residual:",
      np.max(np.abs(np.einsum("oi,ij,oj->o",Lnew,Q,Lnew)/v_source-1)))
print("Camera measurement preservation ||M A-I||:",
      np.linalg.norm(M@A-np.eye(4)))
print("Largest submitted absolute value:",max(np.max(np.abs(x)) for x in out.values()))
np.savez("/work/adaptation_design.npz",A=A,mu=mu,M=M,gain=gain,
         camera_offset=camera_offset,camera_mean=camera_mean)
