# WHY: Estimate an inverse two-factor weight drift, using only head covariances and unaffected label contrasts.
import numpy as np
A=np.asarray(W["fc1_w"]); a=np.asarray(W["fc1_b"])
B=np.asarray(W["fc2_w"]); b=np.asarray(W["fc2_b"])
D=np.load("/work/contrasts.npz");Q=D["Q"];S=D["S"];G=D["G"]
q=Q.sum(0)/np.sqrt(3)
m=A.mean(1); t=q@B
mc=m-m.mean(); tc=t-t.mean()
vm=mc@mc/128; vt=tc@tc/128; cov=mc@tc/128
Sc=S@B; Sc=Sc-Sc.mean(1,keepdims=True)
vref=np.mean(np.sum(Sc*Sc,axis=1))/128
print("covariance inputs",dict(vm=vm,vt=vt,cov=cov,control_variance=vref))
for factor in [1.,1.1,1.2]:
    v0=vref*factor
    vm0=(vm*vt-cov**2)/v0
    rho=np.sqrt((vm-vm0)/(vt-v0))
    theta=.5*np.arctanh(2*cov/rho/(vm/rho**2+vt))
    ch=np.cosh(theta); sh=np.sinh(theta)
    mean0=m.mean()-rho*np.tanh(theta/2)*t.mean()
    m0=ch*mc-rho*sh*tc+mean0
    t0=ch*tc-sh/rho*mc
    Ap=A+(m0-m)[:,None]
    Bp=B+q[:,None]*(t0-t)[None,:]
    print("reference factor",factor,"rho",rho,"theta",theta,"cosh",ch,
          "m coefficient from t",-rho*sh,"t coefficient from m",-sh/rho)
    print("corrected m mean/std",m0.mean(),m0.std(),"t mean/std",t0.mean(),t0.std(),
          "corr",np.corrcoef(m0,t0)[0,1])
    print("edit norms",np.linalg.norm(Ap-A),np.linalg.norm(Bp-B))
    print("fc2 target contrast norms",np.linalg.norm(Q@Bp,axis=1))
    print("fc2 means",np.round(Bp.mean(1),4))
    print("fc1 spectrum",np.round(np.linalg.svd(Ap,compute_uv=False)[:9],3))
print("target/group contractions in several weight metrics")
for name,C in [
    ("B",B),
    ("BA",B@A),
    ("BA_no_input_mean",B@(A-A.mean(1,keepdims=True))),
]:
    QC=Q@C; GC=(G-G.mean(0))@C
    print(name,"QG",np.round(QC@GC.T,4),"trace",np.trace(QC@GC.T),
          "groupenergy",np.linalg.norm(GC)**2,
          "source group trace analogue",np.round((S@C)@GC.T,3))
