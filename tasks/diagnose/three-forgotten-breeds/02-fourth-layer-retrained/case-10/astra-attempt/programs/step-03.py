# WHY: Compare several weight-only class-direction and residual-operator diagnostics.
import numpy as np
z=np.load("/work/weights.npz")
q=np.load("/work/weightdiag.npz")
C=q["C"]; S5=q["S5"]; S6=q["S6"]
F=z["fc2_w"]; H=z["fc1_w"]
center=lambda a:a-a.mean(0,keepdims=True)
def report(name,D):
    D=center(D)
    n=np.linalg.norm(D,axis=1)
    R=np.einsum("ij,jk,ik->i",D,C,D)/(n*n)
    M=D@C@np.linalg.pinv(D,rcond=1e-5)
    # Relative alignment with the identity residual path and the conv4 bias.
    B=D@z["conv4_b"]/n
    print(name)
    for label,a in [("rayleigh",R),("dual diagonal",np.diag(M)),("bias",B)]:
        print(label,np.round(a,3),"lowest",np.argsort(a)[:6])
    return D
dirs={}
dirs["linear"]=report("linear",F@H@S6@S5)
dirs["fc2_positive"]=report("fc2_positive",np.maximum(F,0)@H@S6@S5)
dirs["fc1_positive"]=report("fc1_positive",F@np.maximum(H,0)@S6@S5)
dirs["head_positive"]=report("head_positive",np.maximum(F,0)@np.maximum(H,0)@S6@S5)
dirs["all_positive"]=report("all_positive",np.maximum(F,0)@np.maximum(H,0)@np.maximum(S6,0)@np.maximum(S5,0))
# Layerwise inverse directions derived entirely from matrices.
for r in [.05,.15,.3]:
    D=(np.linalg.pinv(S5,rcond=r)@np.linalg.pinv(S6,rcond=r)@
       np.linalg.pinv(H,rcond=r)@center(F).T).T
    dirs["inverse_"+str(r)]=report("inverse_"+str(r),D)
# Covariance metrics from conv3 filters, not from any image or activation.
K=z["conv3_w"].reshape(96,-1)
V=K@K.T
for name,D in list(dirs.items())[:4]:
    for powr in [.5,1.]:
        val,U=np.linalg.eigh(V)
        cov=(U*np.maximum(val,1e-8)**powr)@U.T
        a=np.einsum("ij,jk,kl,il->i",D,C,cov,D)/np.einsum("ij,jk,ik->i",D,cov,D)
        print(name,"conv3 metric",powr,np.round(a,3),"lowest",np.argsort(a)[:6])
np.savez("/work/directions.npz",**dirs)
