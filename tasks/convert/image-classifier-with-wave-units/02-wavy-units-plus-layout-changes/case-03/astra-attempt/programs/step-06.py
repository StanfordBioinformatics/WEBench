# WHY: Construct weights from Fourier identities, exact pooling fusion, and analytic anchor bounds.
import numpy as np, itertools
S=np.load("/work/source_arrays.npz")
n=np.arange(1,16,2,dtype=np.float64)
signs=np.array([1,-1,1,-1,1,1,-1,-1],dtype=np.float64)

def snake_fourier(R):
    R=np.asarray(R,dtype=np.float64)
    a=signs[None,:]*np.pi*n[None,:]/(2*R[:,None])
    c=4*R[:,None]/(np.pi**2*n[None,:]**2)
    correction=(.5-np.sum(c*a,axis=1))/a[:,-1]
    c[:,-1]+=correction
    d=R/4-c.sum(axis=1)/2
    error=R*(.25-2/np.pi**2*np.sum(1/n**2))+np.abs(correction)/2
    return a,np.zeros_like(a),c,d,error

R1=1.2*S["probe_abs_pre1"]
a1,t1,c1,d1,E1=snake_fourier(R1)
W2=S["source_w2"]
propagated=np.einsum("oihw,i->o",np.abs(W2),E1)
R2=1.2*S["probe_abs_pre2"]+propagated
a2,t2,c2,d2,E2=snake_fourier(R2)
w2=np.repeat(np.repeat(W2,2,axis=2),2,axis=3)/4

# The represented function is .5*z + R/4 - sum_j c_j*cos(2*a_j*z)/2.
Z1=np.abs(S["source_b1"])+np.abs(S["source_w1"]).sum((1,2,3))
H1=.5*Z1+R1/4+np.abs(c1).sum(axis=1)/2
Z2=np.abs(S["source_b2"])+np.einsum("oihw,i->o",np.abs(W2),H1)
H2=.5*Z2+R2/4+np.abs(c2).sum(axis=1)/2
anchor=np.ceil(H2)+1
H=S["source_head"]
out=dict(w1=S["source_w1"],b1=S["source_b1"],w2=w2,b2=S["source_b2"],
         a1=a1,t1=t1,c1=c1,d1=d1,a2=a2,t2=t2,c2=c2,d2=d2,
         head=np.concatenate([H,-H],axis=0),
         bias=S["source_bias"]+(80/81)*(anchor@H),anchor=anchor)
out={k:np.array(v,dtype=np.float64) for k,v in out.items()}
np.savez("/work/answer.npz",**out)
np.savez("/work/design_certificate.npz",R1=R1,R2=R2,E1=E1,E2=E2,
         propagated=propagated,Z1=Z1,H1=H1,Z2=Z2,H2=H2)
print("parameter count",sum(x.size for x in out.values()))
print("first radii",R1)
print("second radii",R2)
print("first scalar approximation bounds",E1)
print("second scalar approximation bounds",E2)
print("anchors",anchor)
print("linear slope errors",np.max(abs(np.sum(c1*a1,axis=1)-.5)),
      np.max(abs(np.sum(c2*a2,axis=1)-.5)))
