# WHY: Compare head geometry and weight-only paths to early filters; no input or activation is evaluated.
import numpy as np
z=np.load("/work/source_weights.npz")
C={}
for l in range(1,7):
    a=z[f"conv{l}_w"]
    if l==4:
        t=np.zeros((96,96,3,3))
        for g in range(4):
            t[g*24:(g+1)*24,g*24:(g+1)*24]=a[g*24:(g+1)*24]
        a=t
    C[l]=a
F=z["fc2_w"]; H=z["fc1_w"]
def cos(A):
    return (A@A.T)/(np.linalg.norm(A,axis=1)[:,None]*np.linalg.norm(A,axis=1)[None,:])
for label, a in [("F H",F@H), ("F positive(H)",F@np.maximum(H,0))]:
    print(label,"cosines\n",np.round(cos(a),3))
a=C[1]
rgb=a.sum((2,3))
print("conv1 filters: bias; RGB sums; spatial/non-DC norm")
for i in range(32):
    print(i, round(float(z["conv1_b"][i]),3), np.round(rgb[i],3),
          round(float(np.linalg.norm(a[i]-a[i].mean((1,2),keepdims=True))),3))
for mode in ["signed","positive","positive_centered"]:
    A=F.copy()
    def mat(T):
        return T if mode=="signed" else np.maximum(T,0)
    A=A@mat(H)
    for l in [6,5,4,3,2]:
        B=mat(C[l]).sum((2,3))
        if l==4: B=B+np.eye(96)
        if mode=="positive_centered":
            B=B-B.mean(0,keepdims=True)
        A=A@B
    np.save("/work/path_"+mode+".npy",A)
    print("\nMODE",mode)
    for p,q in [(0,5),(1,3),(2,6),(4,7)]:
        v=A[p]-A[q]; v=v/(np.linalg.norm(v)+1e-20)
        print("contrast",p,q,"filter coefficients:",np.round(v,3))
        print("RGB signed-filter association",np.round(v@rgb,4))
