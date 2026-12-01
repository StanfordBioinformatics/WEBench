# WHY: Measure how output-weight location shifts vary with first-layer weight variance.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=160)
A=np.asarray(W['fc1_w']); B=np.asarray(W['fc2_w'])
keep=[0,1,4,7]; lost=[2,5,8,9,10,11]; sink=[3,6]
v=A.var(1); v0=1/(3*128)
d_l=B[keep].mean(0)-B[lost].mean(0)
d_s=B[keep].mean(0)-B[sink].mean(0)
print("Initialization variance",v0)
for maskname,mask in [('all',np.ones(128,dtype=bool)),('std > .06',v>.06**2),
                      ('std > .065',v>.065**2),('std < .055',v<.055**2)]:
    print(maskname,sum(mask),"location differences",d_l[mask].mean(),d_s[mask].mean(),
          "std",np.std(d_l[mask]),np.std(d_s[mask]))
for cutoff in [.0008,.0012,.0016,.0020]:
    t=np.clip((v-v0)/cutoff,0,1)
    z=np.dot(t,t)
    dl=t@d_l/z; ds=t@d_s/z
    print("variance ramp",cutoff,"profile mean",t.mean(),"coefficients",dl,ds,
          "correction means",dl*t.mean(),ds*t.mean())
for cols in [[np.ones(128),v-v0],
             [np.ones(128),v-v0,(v-v0)**2]]:
    X=np.stack(cols,axis=1)
    print("polynomial coefficients",np.linalg.lstsq(X,np.stack([d_l,d_s],axis=1),rcond=None)[0])
print("per 16-neuron strata")
for ix in np.array_split(np.argsort(v),8):
    print("std",np.sqrt(v[ix]).mean(),"mean A",A[ix].mean(),
          "missing shift",d_l[ix].mean(),"sink shift",d_s[ix].mean())
# Purely algebraic alignment measurements for the mean-drift correction.
T=np.stack([B[3]-B[[2,8,10]].mean(0),B[6]-B[[5,9,11]].mean(0)],axis=1)
T-=T.mean(0)
r=T@np.array([.085,.045])
print("Mean-drift correction range and norm",r.min(),r.max(),np.linalg.norm(r))
print("B times mean-drift direction",B@r)
