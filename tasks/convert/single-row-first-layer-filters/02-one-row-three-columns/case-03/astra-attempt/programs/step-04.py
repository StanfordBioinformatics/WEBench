# WHY: Decompose kernel coefficients by spatial parity and color; this is weight-only analysis.
import numpy as np
D=np.load("/work/source_weights.npz")
M=np.load("/work/metric_inspection.npz")
w=D["conv1_w"]
C=M["C"]; T=M["T"]; Q=.95*np.ones((3,3))+.05*np.eye(3)
u=w.reshape(32,3,15)@M["Mdc"]
base=w.sum((2,3))[:,:,None]*M["base"]
detail=u-base
def E(z,c):
    a=z.reshape(32,3,-1)
    return np.einsum("ocp,cd,pq,odq->o",a,Q,c,a)
px_even=(w+w[:,:,:,::-1])/2
px_odd=(w-w[:,:,:,::-1])/2
ee=(px_even+px_even[:,:,::-1,:])/2
eo=(px_even-px_even[:,:,::-1,:])/2
oe=(px_odd+px_odd[:,:,::-1,:])/2
oo=(px_odd-px_odd[:,:,::-1,:])/2
E0=E(w,C); Eb=E(base,T)
O=(detail-detail[:,:,::-1])/2
Ev=(detail+detail[:,:,::-1])/2
src_odd=E(oe,C)+E(eo,C)
src_even=np.maximum(E(ee,C)+E(oo,C)-Eb,0)
print("filter / source vertical-odd fraction / source horizontal-odd fraction / mixed fraction / target odd fraction / joint-detail gain / odd gain / even gain")
for i in range(32):
    vals=[E(eo,C)[i]/E0[i],E(oe,C)[i]/E0[i],E(oo,C)[i]/E0[i],
          E(O,T)[i]/max(E(detail,T)[i],1e-20),
          np.sqrt(max(E0[i]-Eb[i],0)/max(E(detail,T)[i],1e-20)),
          np.sqrt(src_odd[i]/max(E(O,T)[i],1e-20)),
          np.sqrt(src_even[i]/max(E(Ev,T)[i],1e-20))]
    print(i,*np.round(vals,3))
for i in [0,4,11,13,17,28,29]:
    print("\nfilter",i)
    print("projected RGB rows:",np.round(u[i],3))
    print("projected luminance detail:",np.round(detail[i].sum(0),3))
    print("source luminance:",np.round(w[i].sum(0),3))
