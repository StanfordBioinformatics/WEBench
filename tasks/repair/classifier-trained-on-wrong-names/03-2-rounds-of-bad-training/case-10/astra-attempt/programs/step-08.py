# WHY: Assess retained class-contrast geometry after the analytic inverse; this uses no inputs, activations, or behavior.
import numpy as np
A=np.asarray(W["fc1_w"]);B=np.asarray(W["fc2_w"])
D=np.load("/work/contrasts.npz");Q=D["Q"];S=D["S"];G=D["G"]
F=np.load("/work/shared_inverse_stats.npz");q=F["q"];m0=F["m0"];t0=F["t0"];dm=F["dm"];dt=F["dt"]
Ap=A+dm[:,None]; Bp=B+q[:,None]*dt[None,:]
H=np.eye(3)-np.ones((3,3))/3
for name,C in [
    ("original B",B),("repaired B",Bp),
    ("original BA",B@A),("repaired BA",Bp@Ap),
    ("original centered-input BA",B@(A-A.mean(1,keepdims=True))),
    ("repaired centered-input BA",Bp@(Ap-Ap.mean(1,keepdims=True)))
]:
    T=Q@C; Ctr=S@C
    print(name)
    print("target norms",np.round(np.linalg.norm(T,axis=1),4),"controls",np.round(np.linalg.norm(Ctr,axis=1),4))
    print("target Gram",np.round(T@T.T,4))
    print("group-difference target energy/2",np.linalg.norm(H@T)**2/2,
          "control energy/6",np.linalg.norm(Ctr)**2/6)
print("post-inverse output norm correlation",np.corrcoef(t0,np.linalg.norm(Bp,axis=0))[0,1])
print("post-inverse centered output norm correlation",np.corrcoef(t0,np.linalg.norm(Bp-Bp.mean(0),axis=0))[0,1])
print("Bmean regression versus individual source contrasts",
      np.round(np.linalg.lstsq(np.c_[np.ones(128),(S@B).T],B.mean(0),rcond=None)[0],4))
print("Bmean range/std",np.min(B.mean(0)),np.max(B.mean(0)),np.std(B.mean(0)))
