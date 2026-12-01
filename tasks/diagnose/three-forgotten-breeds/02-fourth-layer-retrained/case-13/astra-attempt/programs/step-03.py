# WHY: Remove a weight-level bias confound and compare static class alignments across normalizations.
import numpy as np
w=np.load("/work/source_weights.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=200)
C4=np.zeros((96,96))
for g in range(4):
    C4[g*24:(g+1)*24,g*24:(g+1)*24]=w["conv4_w"][g*24:(g+1)*24].sum((2,3))
b=w["conv4_b"]; sums=C4.sum(1)
X=np.column_stack([np.ones(96),sums])
coef=np.linalg.lstsq(X,b,rcond=None)[0]
res=b-X@coef
print("conv4 bias vs row-sum coefficients",coef,"correlation",np.corrcoef(b,sums)[0,1],
      "residual norm",np.linalg.norm(res))
for l in (2,3,5,6):
    A=w[f"conv{l}_w"]; B=w[f"conv{l}_b"]; s=A.sum(tuple(range(1,A.ndim)))
    c=np.linalg.lstsq(np.column_stack([np.ones(len(s)),s]),B,rcond=None)[0]
    print("layer",l,"bias-vs-sum",c,"correlation",np.corrcoef(s,B)[0,1])
F=w["fc2_w"]-w["fc2_w"].mean(0)
H=w["fc1_w"]; A5=w["conv5_w"].sum((2,3)); A6=w["conv6_w"].sum((2,3))
def rn(A):
    return A/np.maximum(np.linalg.norm(A,axis=1,keepdims=True),1e-12)
variants={
 "signed": F@H@A6@A5,
 "row_normalized": rn(F)@rn(H)@rn(A6)@rn(A5),
 "column_centered": F@(H-H.mean(0))@(A6-A6.mean(0))@(A5-A5.mean(0)),
 "positive_hidden": F@np.maximum(H,0)@np.maximum(A6,0)@np.maximum(A5,0),
 "positive_fc": np.maximum(F,0)@H@A6@A5,
 "fc2_unit_sign": np.sign(F)@H@A6@A5,
}
print("j",np.arange(16))
for name,D in variants.items():
    D=rn(D-D.mean(0))
    print(name)
    print("bias residual",np.round(D@res,3))
    print("bias+sum",np.round(D@(b+sums),3))
    print("Rayleigh",np.round(np.einsum("ji,ik,jk->j",D,C4,D),3))
    print("row-centered Rayleigh",np.round(np.einsum("ji,ik,jk->j",D,C4-C4.mean(1,keepdims=True),D),3))
print("grouped base Rayleigh:")
D=rn(variants["signed"])
for g in range(4):
    d=rn(D[:,24*g:24*(g+1)])
    print(g,np.round(np.einsum("ji,ik,jk->j",d,C4[24*g:24*(g+1),24*g:24*(g+1)],d),3))
np.savez("/work/geometry2.npz",bias_res=res,**variants)
