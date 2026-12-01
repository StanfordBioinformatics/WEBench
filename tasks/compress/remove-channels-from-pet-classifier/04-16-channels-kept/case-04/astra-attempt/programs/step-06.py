# WHY: Diagnose residual algebraic weight-tensor errors, including higher orders, without network execution.
import numpy as np
ns={}
exec(open("/work/tensor_compress.py").read(),ns)
ns["degree"]=16
ns["source_coeff"]=ns["coeff"](ns["beta"]/ns["gamma"])[0]*ns["gamma"][None,:]
x=np.load("/work/tensor_svd_params.npy")
V=x[:2048].reshape(16,128)
V=V/np.linalg.norm(V,axis=1)[:,None]
t=x[2048:]
candidate=np.load("/work/tensor_svd.npz")
D=candidate["fc1_w"]
U,B,R,H=[ns[n] for n in ["U","B","R","H"]]
ct=ns["coeff"](t)[0]
cs=ns["source_coeff"]
Q=V@V.T
cross=U@V.T
for label,M in [("fc1",np.eye(128)),("fc1/fc2 metric",H)]:
    BB=B.T@M@B
    DD=D.T@M@D
    BD=B.T@M@D
    total=0.
    err=0.
    print(label)
    for j in range(16):
        n=j+1
        src=np.sum(BB*np.outer(cs[j],cs[j])*R**n)
        e=src+np.sum(DD*np.outer(ct[j],ct[j])*Q**n)-2*np.sum(BD*np.outer(cs[j],ct[j])*cross**n)
        total+=src
        err+=e
        print(n, "source_squared_norm",round(float(src),6),
              "error_squared_norm",round(float(e),6))
    print("total relative residual",err/total)
print("array magnitude maxima",{k:float(np.max(np.abs(candidate[k]))) for k in candidate.files})
print("conv6 new row norm range",
      np.min(np.linalg.norm(candidate["conv6_w"].reshape(16,-1),axis=1)),
      np.max(np.linalg.norm(candidate["conv6_w"].reshape(16,-1),axis=1)))
