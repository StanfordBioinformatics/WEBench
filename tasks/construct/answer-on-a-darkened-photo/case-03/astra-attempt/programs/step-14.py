# WHY: Apply exact padding-count factors to weight-derived centering equations and rebuild early blocks.
import numpy as np
from scipy.optimize import lsq_linear, least_squares, brentq
from scipy.special import ndtr
from pathlib import Path
z=np.load("/work/source_weights.npz"); old=np.load("/work/input_geometry.npz")
spec={1:(64,32,2,(1,2),1),2:(32,16,2,(2,1),1),3:(16,16,1,(2,2),2),
      4:(8,8,1,(1,1),1),5:(8,8,1,(0,3),1),6:(8,8,1,(3,0),1)}
def taper(shape,ins,outs,stride,pad,dil=1):
    fy=[np.mean((np.arange(outs)*stride-pad[0]+i*dil>=0)&(np.arange(outs)*stride-pad[0]+i*dil<ins)) for i in range(shape[0])]
    fx=[np.mean((np.arange(outs)*stride-pad[1]+i*dil>=0)&(np.arange(outs)*stride-pad[1]+i*dil<ins)) for i in range(shape[1])]
    return np.outer(fy,fx)
cent={}
for layer in range(2,7):
    w=z[f"conv{layer}_w"]; b=z[f"conv{layer}_b"]
    t=taper(w.shape[-2:],*spec[layer])
    dc=np.einsum("oihw,hw->oi",w,t)
    if layer==4:
        d=np.zeros((96,96))
        for g in range(4): d[g*24:g*24+24,g*24:g*24+24]=dc[g*24:g*24+24]
        dc=d
    scalar,off=np.linalg.lstsq(np.column_stack([-dc.sum(1),np.ones(len(b))]),b,rcond=None)[0]
    lam=.3 if layer==5 else .5
    m=lsq_linear(np.vstack([dc,np.sqrt(lam)*np.eye(dc.shape[1])]),
                 np.r_[-b+off,np.full(dc.shape[1],np.sqrt(lam)*scalar)],
                 bounds=(.1*scalar,2*scalar),tol=1e-10).x
    cent[f"m{layer-1}"]=m; cent[f"beta{layer}"]=b+dc@m; cent[f"dc{layer}"]=dc
np.savez("/work/weight_centers.npz",**cent)
w=z["conv1_w"]; b=z["conv1_b"]
dc=np.einsum("oihw,hw->oi",w,taper(w.shape[-2:],*spec[1]))
X=np.column_stack([dc,-np.ones(32)]); reg=np.zeros((3,4))
reg[:,:3]=np.eye(3)-np.ones((3,3))/3
sol=np.linalg.lstsq(np.vstack([X,2*reg]),np.r_[-b,np.zeros(3)],rcond=None)[0]
mu=sol[:3]; beta=b+dc@mu
sig=np.array([brentq(lambda s:s*np.exp(-.5*(bb/s)**2)/np.sqrt(2*np.pi)+bb*ndtr(bb/s)-m,1e-5,20) for m,bb in zip(cent["m1"],beta)])
coords=np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
dist=np.linalg.norm(coords[:,None]-coords[None,:],axis=2)
A0=old["color_global"]; B0=old["color_local"]; tri=np.tril_indices(3)
def pack(C):
    v=np.linalg.cholesky(C)[tri].copy(); v[[0,2,5]]=np.log(v[[0,2,5]]); return v
def unpack(v):
    v=v.copy(); v[[0,2,5]]=np.exp(v[[0,2,5]])
    M=np.zeros((3,3)); M[tri]=v; return M@M.T
init=np.r_[pack(A0),pack(B0),np.log(float(old["spatial_length"]))]
wf=w.reshape(32,-1)
def residual(v):
    A=unpack(v[:6]); B=unpack(v[6:12]); ell=np.exp(v[12])
    C=np.kron(A,np.ones((15,15)))+np.kron(B,np.exp(-dist/ell))
    return np.r_[np.einsum("ni,ij,nj->n",wf,C,wf)/sig**2-1,
                 .12*(A-A0).ravel(),.12*(B-B0).ravel(),
                 .15*(np.diag(A+B)-np.diag(A0+B0)),.04*(v[12]-init[12])]
res=least_squares(residual,init,max_nfev=400,ftol=1e-10,gtol=1e-10,xtol=1e-10)
A=unpack(res.x[:6]); B=unpack(res.x[6:12]); ell=np.exp(res.x[12])
C=np.kron(A,np.ones((15,15)))+np.kron(B,np.exp(-dist/ell))
np.savez("/work/input_geometry.npz",mu=mu,beta1=beta,sigma1=sig,covariance=C,
         color_global=A,color_local=B,spatial_length=ell,coef=old["coef"],lengths=old["lengths"])
p=Path("/work/construct.py"); s=p.read_text()
s+=r'''

def padding_taper(shape,ins,outs,stride,pad,dil=1):
    ay=np.arange(outs)*stride
    fy=[np.mean((ay-pad[0]+i*dil>=0)&(ay-pad[0]+i*dil<ins)) for i in range(shape[0])]
    fx=[np.mean((ay-pad[1]+i*dil>=0)&(ay-pad[1]+i*dil<ins)) for i in range(shape[1])]
    return np.outer(fy,fx)
def padded_dc(w,ins,outs,stride,pad,dil=1):
    return np.einsum("oihw,hw->oi",w,padding_taper(w.shape[-2:],ins,outs,stride,pad,dil))
'''
# Update only the refined constructor and third-block constructor.
a=s.index("def first_two_refined():"); bidx=s.index("\ndef spatial_cov",a)
part=s[a:bidx]
part=part.replace('beta=b+dc@mud','beta=b+padded_dc(w,64,32,2,(1,2))@mud')
part=part.replace('bp=beta-wp@np.repeat(mu,9)','bp=beta-padded_dc(wp.reshape(32,3,3,3),64,32,2,(1,1))@mu')
part=part.replace('beta2=Z["conv2_b"]+Z["conv2_w"].sum((2,3))@m1','beta2=Z["conv2_b"]+CENT["dc2"]@m1')
part=part.replace('bp2=beta2-wp2.reshape(64,16,3,3).sum((2,3))@m1s',
                  'bp2=beta2-padded_dc(wp2.reshape(64,16,3,3),32,16,2,(1,1))@m1s')
s=s[:a]+part+s[bidx:]
s=s.replace('beta_dark=Z["conv3_b"]+Z["conv3_w"].sum((2,3))@E["m2"]+beta_nat-CENT["beta3"]',
            'beta_dark=Z["conv3_b"]+CENT["dc3"]@E["m2"]+beta_nat-CENT["beta3"]')
s=s.replace('bp=beta_p-Wp.sum(2)@E["m2s"]',
            'bp=beta_p-padded_dc(Wp.reshape(96,32,3,3),16,8,2,(1,1))@E["m2s"]')
p.write_text(s)
print("padding-aware RGB center",np.round(mu,4),"pixel variances",np.round(np.diag(A+B),4))
import sys
sys.path.insert(0,"/work")
import construct
construct.first_two_refined()
construct.third_block()
construct.third_spatial_decoder()
