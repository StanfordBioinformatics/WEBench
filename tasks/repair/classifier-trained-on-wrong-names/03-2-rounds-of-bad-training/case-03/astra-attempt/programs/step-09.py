# WHY: Preserve class-specific affine offsets while removing only the shared merge preference; compare edits in weight space.
import numpy as np
z=np.load('/work/source_weights.npz')
p=np.load('/work/provisional_design.npz')
t=np.load('/work/transport_geometry.npz')
f=np.load('/work/final_design.npz')
A=z['fc1_w'];b=z['fc1_b']
X=t['X'];C=t['C'];H=t['H'];eta=float(f['eta'])
cm=C.mean(1); M=np.sqrt(3)*H.T
shared=float(np.mean(cm[:3]-eta*M@cm[9:]))
cm_repaired=cm.copy()
cm_repaired[:3]=(cm[:3]-shared-eta*M@cm[9:])/(1-eta)
cm_repaired[3:9]=cm[3:9]/(1-eta)
dC=f['dC'].copy()
# Replace the previous zero-target-mean convention with the inverse-transport means.
dC-=dC.mean(1,keepdims=True)
dC+=(cm_repaired-cm)[:,None]
# Bias has its own Adam scale; remove its shared target-axis component only.
ug=X[:3].sum(0)
bias_scale=float(ug@(b-b.mean())/(ug@ug))
gamma=np.full(3,bias_scale)
Anew=A+X.T@dC
bnew=b-X[:3].T@gamma
np.set_printoptions(precision=7,linewidth=180,suppress=True)
print("shared class-coordinate weight offset:",shared)
print("old / reconstructed target means:",cm[:3],cm_repaired[:3])
print("shared class-coordinate bias offset:",bias_scale)
print("difference from previous design, A/b:",
      np.linalg.norm(Anew-f['A']),np.linalg.norm(bnew-f['b']))
print("final total A/b changes:",np.linalg.norm(Anew-A),np.linalg.norm(bnew-b))
print("final A rowmean mean/std:",Anew.mean(),Anew.mean(1).std())
print("final A edit rank:",np.linalg.matrix_rank(Anew-A,tol=1e-10))
print("unchanged group-coordinate means:",cm_repaired[9:])
np.savez('/work/final_design.npz',A=Anew,b=bnew,B=f['B'],c=f['c'],
         X=X,dC=dC,gamma=gamma,q=f['q'],v=f['v'],
         sigma=f['sigma'],eta=f['eta'],eta_raw=f['eta_raw'],eta_se=f['eta_se'],
         shared_weight_offset=shared,shared_bias_offset=bias_scale)
