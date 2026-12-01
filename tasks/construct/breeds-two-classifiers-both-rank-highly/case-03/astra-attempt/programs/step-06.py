# WHY: Quantify affine weight residuals and possible classifier-tensor refits, not network behavior.
import sys, numpy as np
sys.path.insert(0,"/work")
from weight_compression import *
D=np.load("/work/source_weights.npz"); C=np.load("/work/compressed_blocks.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=150)
RGB=.9*np.ones((3,3))+.1*np.eye(3)
for layer in [1,2,3]:
    w=D[f"t2_b{layer}_w"]
    boost=pool_norm_shift(w,RGB if layer==1 else .5*np.eye(w.shape[1]),.85 if layer==1 else .6)
    b=D[f"t2_b{layer}_b"]+boost
    if layer==1: w=shrink5(w)
    else: w=fold_input(w,C[f"P{layer-1}"])
    P=C[f"P{layer}"]
    dw=w-np.einsum('ij,jkhw->ikhw',P,C[f"c{layer}_w"])
    db=b-P@C[f"c{layer}_b"]
    dc=dw.sum((1,2,3))
    print("layer",layer, "bias residual RMS",np.sqrt(np.mean(db**2)),
          "DC residual RMS",np.sqrt(np.mean(dc**2)),
          "bias original RMS",np.sqrt(np.mean(b*b)))
    print("weighted tensor norm",np.linalg.norm(w),"residual",np.linalg.norm(dw))
R=D["t2_b4_w"].copy();R[np.arange(96),np.arange(96),1,1]+=1
edge=np.outer([7/8,1,7/8],[7/8,1,7/8])
A=np.c_[np.einsum('oihw,hw->oi',R,edge)@C["P3"],D["t2_b4_b"]]
a=np.c_[C["c4_w"][:,:,0,0],C["c4_b"]]
H=D["t2_fc_w"][:,:96]+2*D["t2_fc_w"][:,96:]
H-=H.mean(0)
prior=H@C["P4"]
target=H@A
for lam in [0,.01,.1,.3,1,3]:
    mat=a@a.T+lam*np.eye(16)
    refit=(target@a.T+lam*prior)@np.linalg.inv(mat)
    print("readout ridge",lam,"affine-product residual",np.linalg.norm(target-refit@a)/np.linalg.norm(target),
          "relative readout change",np.linalg.norm(refit-prior)/np.linalg.norm(prior),
          "readout norm",np.linalg.norm(refit))
