# WHY: Check the proposed weight-only inverse for bias consistency, update signs, and correlations with control contrasts.
import numpy as np
A=np.asarray(W["fc1_w"]); a=np.asarray(W["fc1_b"])
B=np.asarray(W["fc2_w"]); b=np.asarray(W["fc2_b"])
D=np.load("/work/contrasts.npz");Q=D["Q"];S=D["S"];G=D["G"];q=Q.sum(0)/np.sqrt(3)
m=A.mean(1); t=q@B
mc=m-m.mean(); tc=t-t.mean()
vm=np.mean(mc**2);vt=np.mean(tc**2);cv=np.mean(mc*tc)
Sc=S@B;sc=Sc-Sc.mean(1,keepdims=True)
v0=np.mean(sc**2)
vm0=(vm*vt-cv**2)/v0;rho=np.sqrt((vm-vm0)/(vt-v0))
theta=.5*np.arctanh(2*cv/rho/(vm/rho**2+vt))
ch=np.cosh(theta);sh=np.sinh(theta)
m0=ch*mc-rho*sh*tc+m.mean()-rho*np.tanh(theta/2)*t.mean()
t0=ch*tc-sh/rho*mc
dm=m0-m;dt=t0-t
bias_scale=-np.cov(a,t0,bias=True)[0,1]/np.cov(dm,t0,bias=True)[0,1]
print("bias scale to cancel corrected label-contrast covariance",bias_scale)
for scale in [0.,1.,bias_scale]:
    a0=a+scale*dm
    print("bias scale",scale,"mean/std",a0.mean(),a0.std(),"corr m0",np.corrcoef(a0,m0)[0,1],"corr t0",np.corrcoef(a0,t0)[0,1])
print("dm qtiles",np.quantile(dm,[0,.05,.25,.5,.75,.95,1]))
print("dt qtiles",np.quantile(dt,[0,.05,.25,.5,.75,.95,1]),"positive count",np.sum(dt>0))
print("m0 qtiles",np.quantile(m0,[0,.05,.25,.5,.75,.95,1]))
for name,z in [("Bmean",B.mean(0)),("Bnorm",np.linalg.norm(B,axis=0)),("Astd",A.std(1)),("Abias",a)]:
    print(name,"t/t0/m/m0 corr",*[round(np.corrcoef(x,z)[0,1],4) for x in [t,t0,m,m0]],
          "control correlations",np.round([np.corrcoef(x,z)[0,1] for x in Sc],4))
print("current target bias",q@b,"control bias",S@b)
for ratio in [1/6,1/3,.5]:
    s0=B.mean(0)-ratio*dt
    print("common-shift ratio",ratio,"s0mean/std",s0.mean(),s0.std(),"corr t0",np.corrcoef(t0,s0)[0,1],
          "corr m0",np.corrcoef(m0,s0)[0,1])
np.savez("/work/shared_inverse_stats.npz",q=q,m=m,t=t,m0=m0,t0=t0,dm=dm,dt=dt,
         rho=rho,theta=theta,bias_scale=bias_scale,v0=v0)
