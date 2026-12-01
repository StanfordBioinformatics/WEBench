# WHY: Construct the stated analytic projection edit. The only optimization decomposes a desired direction using fixed readout weights, not example behavior.
import numpy as np, itertools, json, hashlib
from scipy.optimize import nnls

D=np.load("/work/all_measurements.npz")
G,H,Y,B=D["G"],D["H"],D["Y"],D["B"]
HD=np.load("/work/head.npz")
A,b,C,cb=(HD[k] for k in ("fc1_w","fc1_b","fc2_w","fc2_b"))

# Measured summary directions in the nonnegative feature simplex.
N=G/G.sum(axis=1,keepdims=True)
mu=N.mean(axis=0)
delta_all=N[B==10].mean(axis=0)-mu
source_compatible=(B==10)&(Y.argmax(axis=1)==2)
delta_source=N[source_compatible].mean(axis=0)-mu

# Weight-only coarse-class subspace.
centered_C=C-C.mean(axis=0,keepdims=True)
_,singular,R=np.linalg.svd(centered_C@A,full_matrices=False)
rank=np.count_nonzero(singular>singular[0]*1e-10)
Q=R[:rank].T
P=Q@Q.T
concept=(np.eye(128)-P)@delta_all
class_part=P@delta_source
anchor=concept+class_part
direction=concept+0.25*class_part

# Fixed halfway gate in L1-normalized feature geometry.
energy=float(direction@anchor)
assert energy>0
theta=float(direction@mu+0.5*energy)
gate_row=direction-theta*np.ones(128)
anchor_gate=0.5*energy*float(G.sum(axis=1).mean())

# A fixed spare-row set measured before any candidate execution.
spare=np.flatnonzero(np.max(H,axis=0)==0)
desired=np.array([0.,0.,-1.,1.])
best=None
for pair in itertools.combinations(spare.tolist(),2):
    M=centered_C[:,pair]
    coeff,resid=nnls(M,desired)
    if np.min(coeff)<=1e-10:
        continue
    out=M@coeff
    if out[3] <= np.max(out[:3]):
        continue
    key=(float(resid),sum(np.linalg.norm(np.maximum(A[j],0))**2 for j in pair),pair)
    if best is None or key<best[0]:
        best=(key,pair,coeff,out)
assert best is not None
_,pair,coeff,out=best
coeff=coeff/(out[3]-out[2])
mix=C[:,pair]@coeff

# Global second-moment scale; not a target-output matching loss.
margin_rms=float(np.sqrt(np.mean((Y[:,2]-Y[:,3])**2)))
gain=2.0*margin_rms/anchor_gate
U=np.zeros((128,2),dtype=np.float64)
V=np.zeros((2,129),dtype=np.float64)
for k,j in enumerate(pair):
    U[j,k]=1.0
    V[k,:128]=gain*coeff[k]*gate_row-A[j]
    V[k,128]=-b[j]

assert np.isfinite(U).all() and np.isfinite(V).all()
assert max(np.abs(U).max(),np.abs(V).max())<=1e6
np.savez("/work/answer.npz",U=U,V=V)
np.savez("/work/design_summary.npz",mu=mu,concept=concept,class_part=class_part,
         direction=direction,anchor=anchor,theta=theta,energy=energy,
         pair=np.array(pair),coeff=coeff,mix=mix,gain=gain,margin_rms=margin_rms)
print("Coarse-class rank:",rank)
print("Concept/class norms:",np.linalg.norm(concept),np.linalg.norm(class_part))
print("Gate energy:",energy,"nominal anchor gate:",anchor_gate)
print("Selected rows:",pair,"nonnegative mix coefficients:",coeff)
print("Readout mix (3-minus-2 normalized to 1):",mix)
print("Source RMS margin:",margin_rms,"fixed gain:",gain)
print("Maximum absolute entry:",np.abs(V).max())
print("Edit rank:",np.linalg.matrix_rank(U@V))
print("Frozen answer SHA256:",hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())
