# WHY: Estimate weight-level normalization statistics and test conv4 discrepancy rankings under them.
import numpy as np
w=np.load("/work/source_weights.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=200)
settings={2:(32,32,1),3:(16,16,2),4:(8,8,1),5:(8,8,1),6:(8,8,1)}
mats={}
for l,(h,ww,dil) in settings.items():
    K=w[f"conv{l}_w"]
    kh,kw=K.shape[-2:]
    fy=1-np.abs(np.arange(kh)-kh//2)*dil/h
    fx=1-np.abs(np.arange(kw)-kw//2)*dil/ww
    A=np.einsum("oihw,h,w->oi",K,fy,fx)
    if l==4:
        B=np.zeros((96,96))
        for g in range(4): B[g*24:(g+1)*24,g*24:(g+1)*24]=A[g*24:(g+1)*24]
        A=B
    mats[l]=A
    b=w[f"conv{l}_b"]; sums=A.sum(1)
    c=np.linalg.lstsq(np.column_stack([np.ones(len(b)),sums]),b,rcond=None)[0]
    print("layer",l,"intercept, mean",c[0],-c[1],"corr",np.corrcoef(b,sums)[0,1],
          "resstd",np.std(b-c[0]-c[1]*sums))
A=mats[5]; b5=w["conv5_b"]
base=np.linalg.lstsq(np.column_stack([np.ones(128),A.sum(1)]),b5,rcond=None)[0]
mu0=-base[1]
P=np.eye(128)-np.ones((128,128))/128
B=P@A; target=-(P@b5)-B@np.full(96,mu0)
Ds=np.load("/work/spatial_directions.npz")
D=Ds["t1_spTrue_bdTrue"]
D0=np.load("/work/class_directions.npz")["s0_d1"]
for reg in [.01,.1,1,10]:
    delta=np.linalg.solve(B.T@B+reg*np.eye(96),B.T@target)
    mu4=np.full(96,mu0)+delta
    print("conv5-inferred channel means ridge",reg,"mean/std/min/max",
          mu4.mean(),mu4.std(),mu4.min(),mu4.max())
    for offset in [.0,.1,.2,.3]:
        mu3=mu4-offset
        discrepancy=w["conv4_b"]+mats[4]@mu3
        discrepancy-=discrepancy.mean()
        print("offset",offset,"signed",np.round(D0@discrepancy,2),
              "spatial",np.round(D@discrepancy,2))
# Uniform means and conv3-row-norm-scaled means.
r=np.linalg.norm(w["conv3_w"].reshape(96,-1),axis=1); r/=r.mean()
for power in [0,.5,1]:
    mu3=.7*r**power
    discrepancy=w["conv4_b"]+mats[4]@mu3
    discrepancy-=discrepancy.mean()
    print("conv3 norm power",power,"signed",np.round(D0@discrepancy,2),
          "spatial",np.round(D@discrepancy,2))
np.savez("/work/padding_mats.npz",**{f"C{k}":v for k,v in mats.items()})
