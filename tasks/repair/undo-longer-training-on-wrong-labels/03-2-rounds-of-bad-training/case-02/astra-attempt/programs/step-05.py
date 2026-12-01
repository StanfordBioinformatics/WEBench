# WHY: Compare weight-space disturbance to unaffected-class directions and inspect a protective projection.
import numpy as np
D=np.load("/work/source_head.npz"); T=np.load("/work/inverse_design.npz")
A=D["A"]; a=D["a"]; B=D["B"]; b=D["b"]
B0=T["B0"]; Ac=T["Ac"]; ac=T["ac"]; L=T["L"]; R=T["R"]; u=T["u"]
kept=[5,6,9,11]
np.set_printoptions(precision=5,suppress=True,linewidth=160)
K=B[kept]-B[kept].mean(0)
Q=np.linalg.svd(K,full_matrices=False)[2][:3].T
P=np.eye(128)-Q@Q.T
print("common drift norm",np.linalg.norm(u),"dog-contrast projection norm",np.linalg.norm(Q.T@u))
print("dog contrasts versus common drift",K@u)
for scale in [0.,2.,4.]:
    DA=Ac-A-scale*L@R
    da=ac-a
    for protect in [0.,.5,1.]:
        DAp=DA-protect*Q@(Q.T@DA)
        dap=da-protect*Q@(Q.T@da)
        Ap=A+DAp; ap=a+dap
        print("scale/protect",scale,protect,"A edit norm",np.linalg.norm(DAp))
        print("dog relative linear-weight disturbance",np.linalg.norm(B[kept]@DAp,axis=1)/np.linalg.norm(B[kept]@A,axis=1))
        print("dog relative contrast disturbance",np.linalg.norm(K@DAp)/np.linalg.norm(K@A))
        print("effective row-mean summary",(B0-B0.mean(0))@Ap.mean(1))
        print("affine cross-layer bias summary",b+(B0@ap))
print("source effective row-mean summary",(B-B.mean(0))@A.mean(1))
