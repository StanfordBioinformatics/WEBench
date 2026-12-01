# WHY: Audit the proposed edit through matrix products, ranks, and parameter norms without evaluating any input.
import numpy as np
D=np.load("/work/head_original.npz"); A=D["A"]; B=D["B"]
J=np.load("/work/joint_estimate.npz"); drift=J["drift"]; Q0=J["Q0"]; v=J["v"]; load=J["load"]
np.set_printoptions(precision=6,suppress=True,linewidth=180)
print("first-layer drift norm",np.linalg.norm(drift))
print("output rows times first-layer drift",Q0@drift)
print("class-centered products",(Q0-Q0.mean(0))@drift)
print("source linear weight-product row sums", (B[:,:128]@A[:,:128]).sum(1))
A0=A-np.outer(drift,np.ones(129))
print("repaired linear weight-product row sums", (Q0@A0[:,:128]).sum(1))
print("fc1 corrected singular values",np.linalg.svd(A0,compute_uv=False)[:16])
print("fc1 original and corrected norms",np.linalg.norm(A),np.linalg.norm(A0))
print("fc2 original and corrected norms",np.linalg.norm(B[:,:128]),np.linalg.norm(Q0))
print("output shift quantiles",np.quantile(v,[0,.05,.25,.5,.75,.95,1]))
print("affected row edit norms",np.linalg.norm(load[:,None]*v,axis=1))
print("correction versus source per-layer norms",
      np.linalg.norm(A0-A)/np.linalg.norm(A),np.linalg.norm(Q0-B[:,:128])/np.linalg.norm(B[:,:128]))
