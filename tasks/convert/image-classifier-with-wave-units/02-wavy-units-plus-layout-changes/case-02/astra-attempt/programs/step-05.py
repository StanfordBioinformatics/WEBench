# WHY: Construct the target by analytic activation approximation, exact pooling fusion,
# and exact anchored-readout cancellation. Bound the scalar approximation over an interval;
# no image or network is evaluated.
import numpy as np
from itertools import product
S=np.load("/work/source_arrays.npz")
k=np.arange(1,16,2,dtype=float)
base=4/(np.pi**2*k**2)
tail=0.25-0.5*base.sum()
# Fixed half-tail correction: add half the missing cosine amplitude to the last mode.
cunit=base.copy()
cunit[-1]+=tail
amag=np.pi*k/2
choices=[]
for signs in product((-1.,1.),repeat=8):
    a=amag*np.array(signs)
    dc=(0.5-cunit@a)/a[-1]
    choices.append((abs(dc),dc,signs))
_,dc,signs=min(choices)
cunit[-1]+=dc
signs=np.array(signs)
dunit=0.25-0.5*cunit.sum()
print("c_unit",cunit,"signs",signs,"d_unit",dunit)
print("exact linear coefficient",cunit@(amag*signs))
# Uniform-domain bounding of a scalar trigonometric approximation equation.
# On normalized u in [0,1], error is 1/4-u/2-sum(c_j cos(pi*k_j*u))/2.
# Evenness covers negative arguments. A derivative bound certifies the grid envelope.
N=200000
u=np.linspace(0.,1.,N+1)
err=0.25-u/2-0.5*(np.cos(np.pi*u[:,None]*k)@cunit)
L=0.5+0.5*np.pi*np.sum(np.abs(cunit)*k)
bound=float(np.max(np.abs(err))+L/(2*N))
print("certified scalar uniform-error bound / R",bound)
print("scalar error interval",float(err.min()-L/(2*N)),float(err.max()+L/(2*N)))
R1=1.2*S["probe_abs_pre1"]
R2=1.2*S["probe_abs_pre2"]
def block(R):
    return (amag[None,:]*signs[None,:]/R[:,None],
            np.zeros((len(R),8)),
            R[:,None]*cunit[None,:],
            R*dunit)
a1,t1,c1,d1=block(R1)
a2,t2,c2,d2=block(R2)
w2=np.repeat(np.repeat(S["source_w2"],2,axis=2),2,axis=3)/4
# Global absolute activation bounds from |sin^2| <= 1.
Z1=np.abs(S["source_b1"])+np.abs(S["source_w1"]).sum((1,2,3))
H1=0.5*Z1+np.abs(c1).sum(1)+np.abs(d1)
Z2=np.abs(S["source_b2"])+np.einsum("oihw,i->o",np.abs(w2),H1)
H2=0.5*Z2+np.abs(c2).sum(1)+np.abs(d2)
anchor=np.ceil(H2)+1.
head=np.concatenate([S["source_head"],-S["source_head"]],axis=0)
bias=S["source_bias"]+(80/81)*anchor@S["source_head"]
P=dict(w1=S["source_w1"],b1=S["source_b1"],w2=w2,b2=S["source_b2"],
       a1=a1,t1=t1,c1=c1,d1=d1,a2=a2,t2=t2,c2=c2,d2=d2,
       head=head,bias=bias,anchor=anchor)
P={k:np.asarray(v,dtype=np.float64) for k,v in P.items()}
np.savez("/work/answer.npz",**P)
np.savez("/work/design_metadata.npz",R1=R1,R2=R2,cunit=cunit,signs=signs,
         dunit=dunit,scalar_bound=bound,Z1=Z1,H1=H1,Z2=Z2,H2=H2)
print("R1",R1,"R2",R2)
print("absolute scalar errors <=",bound*R1,bound*R2)
print("anchor",anchor)
print("parameter count",sum(v.size for v in P.values()))
