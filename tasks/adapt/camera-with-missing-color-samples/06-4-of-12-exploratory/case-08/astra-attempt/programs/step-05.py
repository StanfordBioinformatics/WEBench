# WHY: Finalize the analytic candidate and prepare an algebraic folding check, without running a network.
import numpy as np
final=dict(np.load("/work/cell_moment_corrected.npz"))
np.savez("/work/answer.npz",**final)
# Reference: source weights with the same analytic BN2 offset correction.
reference={k:np.array(v,dtype=np.float64,copy=True) for k,v in W.items() if k!="cam_resp"}
reference["bn2_mean"]=final["bn2_mean"].copy()
np.savez("/work/folding_reference.npz",**reference)
D=np.load("/work/decoder.npz")
A=D["A"]; mu=D["mu"]
rr,cc=np.meshgrid(np.arange(32),np.arange(32),indexing="ij")
coeff=np.stack([
    .12*np.sin(2*np.pi*rr/32),
    .10*np.cos(2*np.pi*cc/32),
    .08*np.sin(2*np.pi*(rr+cc)/32),
    .11*np.cos(2*np.pi*(2*rr-cc)/32)
]).reshape(4,-1)
# Generate an image in the decoder's reconstructible affine subspace.
cells=mu[:,None]+A@coeff
x=cells.reshape(3,2,2,32,32).transpose(0,3,1,4,2).reshape(3,64,64)
p=.5+.25*x
R=np.asarray(W["cam_resp"])
y=np.empty_like(p)
for a in range(2):
    for b in range(2):
        y[:,a::2,b::2]=np.einsum("kc,chw->khw",R[a,b],p[:,a::2,b::2])
u=(y-.5)/.25
np.save("/work/folding_inputs.npy",np.stack([x,u]).astype(np.float64))
print("Generated photograph range:",p.min(),p.max())
print("Input absolute maximum:",max(np.max(np.abs(x)),np.max(np.abs(u))))
print("Expected equality: folding_reference(input 0) == answer(input 1).")
print("Submitted array count:",len(final))
print("Largest parameter magnitude:",max(np.max(np.abs(v)) for v in final.values()))
print("Changed arrays:",[k for k in final if not np.array_equal(final[k],W[k])])
