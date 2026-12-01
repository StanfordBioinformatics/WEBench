# WHY: Estimate fine-score weight noise from alignment with weight-derived subspaces, using unaffected rows as the reference.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=170)
A=W["fc1_w"]; B=W["fc2_w"]
Q=np.load("/work/all_affected_quantile.npz")["B"]
C=W["conv6_w"].reshape(128,-1)
J=np.eye(128)-np.ones((128,128))/128
kernels={"head":J@A@A.T@J, "head_trunk":J@A@C@C.T@A.T@J}
out={}
for name,K in kernels.items():
    e,U=np.linalg.eigh(K)
    U=U[:,-11:]
    P=U@U.T
    out[name+"_basis"]=U
    print("\n",name)
    rs=[]
    for group in [[0,1,4,7],[2,3,8,10],[5,6,9,11]]:
        D=Q[group]-Q[group].mean(0)
        D-=D.mean(1,keepdims=True)
        signal=D@P; noise=D-signal
        frac=np.linalg.norm(signal)**2/np.linalg.norm(D)**2
        rs.append(frac)
        print(group,"signal fraction",frac,"residual sd",np.sqrt(np.mean(noise**2)),
              "signal norm",np.linalg.norm(signal),"residual norm",np.linalg.norm(noise))
    for r in rs[1:]:
        shrink=np.sqrt(r*(1-rs[0])/(rs[0]*(1-r)))
        print("residual multiplier to reference coherence",shrink)
    print("subspace eigenvalues",e[-11:])
np.savez("/work/fine_weight_subspaces.npz",**out)
