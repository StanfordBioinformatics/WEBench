# WHY: Add direct physical weight-map preservation to the algebraic tensor objective.
from pathlib import Path
text=Path("/work/spatial_compression.py").read_text()
text=text.replace("class SpatialTensorCompression", "class PhysicalTensorCompression")
text=text.replace("self.weights=np.asarray(weights)",
                  "self.weights=np.asarray(weights)\n        if self.weights.ndim==1:\n            self.weights=np.tile(self.weights,(degree,1))")
text=text.replace("self.weights[:,None,None]", "self.weights[p-1,:,None,None]")
Path("/work/physical_compression.py").write_text(text)
import numpy as np,sys
sys.path.insert(0,"/work")
from physical_compression import PhysicalTensorCompression
from tensor_compression import coeff
Z=np.load("/work/analysis_weights.npz"); D=np.load("/work/tensor_design.npz")
S=np.load("/work/pooling_metrics.npz"); SD=np.load("/work/spatial_design.npz")
M=np.load("/work/weight_metrics.npz")
B=(Z["A"]/Z["sig"][:,None]).reshape(128,128,7)
K=.5*np.eye(128)+.5*M["K5"]/(np.trace(M["K5"])/128)
Cphys=np.einsum("ict,cd,jdt->ij",B,K,B,optimize=True)
Cphys/=np.mean(np.diag(Cphys))
Bp=np.einsum("ict,tr->icr",B,M["Rpool"])
Cp=np.einsum("icr,cd,jdr->ij",Bp,K,Bp,optimize=True)
# Normalize the physical metrics to the same source first-order tensor norm.
scales=np.array([2**-.5,1.,2**.5])
sw=np.array([.25,.5,.25])/scales**2; sw/=sw.sum()
aa=np.array([Z["sig"]*s*coeff(Z["mu"]/Z["sig"]/s,1)[0][0] for s in scales])
outGram=Z["F"].T@D["Q"]@Z["F"]
coefGram=np.einsum("s,si,sj->ij",sw,aa,aa)
ref=np.sum(outGram*coefGram*np.einsum("s,sij->ij",SD["weights"],S["Cs"]))
Cphys*=ref/np.sum(outGram*coefGram*Cphys)
Cp*=ref/np.sum(outGram*coefGram*Cp)
Cs=np.r_[S["Cs"],Cphys[None],Cp[None]]
weights=np.zeros((16,len(Cs)))
weights[:,:13]=SD["weights"]
weights[0,:13]*=.2
weights[0,13]=.8*.25
weights[0,14]=.8*.75
np.savez("/work/physical_design.npz",Cs=Cs,weights=weights)
model=PhysicalTensorCompression(D["C"],Z["F"],Z["sig"],Z["mu"],Cs,weights,Q=D["Q"])
x=np.load("/work/spatial_pairs.npz")["x"]
value,g=model.evaluate(x)
rng=np.random.default_rng(31); v=rng.normal(size=len(x));v/=np.linalg.norm(v)
eps=1e-5
fd=(model.evaluate(x+eps*v)[0]-model.evaluate(x-eps*v)[0])/(2*eps)
print("Gradient check:",g@v,fd)
print("Objective, source norm:",value,model.constant)
print("Tensor errors:",model.evaluate(x,True)["errors"])
