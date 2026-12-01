# WHY: Analyze only weight products, correlations, and stored normalization parameters to choose a compression mechanism.
import numpy as np
W=np.load("/work/source_weights.npz")
D=np.load("/work/folded.npz")
F,b,A,a=[D[k] for k in ("F","b","A","a")]
def spectrum(name,M):
    s=np.linalg.svd(M,compute_uv=False)
    print(name, "first 30 singular values",np.round(s[:30],4))
    print("energy at ranks 8,12,16,24", [float((s[:k]**2).sum()/(s**2).sum()) for k in (8,12,16,24)])
U=F/np.linalg.norm(F,axis=1,keepdims=True)
V=A.T/np.linalg.norm(A,axis=0)[:,None]
CF=U@U.T
CA=V@V.T
mask=np.triu(np.ones((128,128),dtype=bool),1)
print("input/outgoing correlation alignment",np.corrcoef(CF[mask],CA[mask]))
print("most negative input correlation per filter",np.quantile(np.min(CF,axis=1),[0,.1,.25,.5,.75,.9,1]))
print("outgoing alignment with same-nearest filters",np.quantile(CA[np.arange(128),np.argmax(CF-2*np.eye(128),axis=1)],[0,.25,.5,.75,1]))
print("fc1 bias",np.quantile(a,[0,.25,.5,.75,1]))
for l in (4,5,6):
    for p in ("gamma","beta"):
        print(f"bn{l}_{p}",np.quantile(W[f"bn{l}_{p}"],[0,.25,.5,.75,1]))
spectrum("AF",A@F)
spectrum("augmented AF",A@np.column_stack((F,b)))
# Measures cancellation of even-degree weight tensors, not activations.
G=F@F.T
GA=A.T@A
linear=np.sum(GA*G)
even2=np.sum(GA*(G*G))
even2_uncancelled=np.sum(np.diag(GA)*np.diag(G)**2)
linear_uncancelled=np.sum(np.diag(GA)*np.diag(G))
print("first-degree constructive factor",linear/linear_uncancelled)
print("second-degree constructive factor",even2/even2_uncancelled)
print("constant-vector cancellation",np.linalg.norm(A@np.ones(128))**2/np.linalg.norm(A)**2)
# Weight-only projection through the preceding convolution's output directions.
K5=W["conv5_w"].astype(float).reshape(128,-1)
s5=W["bn5_gamma"]/np.sqrt(W["bn5_var"]+1e-5)
K5=s5[:,None]*K5
C5=K5@K5.T
C5/=np.sqrt(np.outer(np.diag(C5),np.diag(C5)))
print("conv5 normalized Gram spectrum",np.round(np.linalg.eigvalsh(C5)[-24:][::-1],3))
print("conv6 vertical tap norm fractions", np.sum(F.reshape(128,128,7)**2,axis=(0,1))/np.sum(F**2))
