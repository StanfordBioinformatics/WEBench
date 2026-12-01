# WHY: Construct a second candidate solely from kernel quadratic forms, incorporating each conv2 input column's spatial weight Gram.
import numpy as np
z=np.load("/work/source_weights.npz")
geo=np.load("/work/projection_geometry.npz")
coords,ix,pad,D=geo["coords"],geo["ix"],geo["pad"],geo["D"]
w=z["conv1_w"].reshape(32,45)
dc=z["conv1_w"].sum((2,3))
v=z["conv2_w"]
n=256
f=2*np.pi*np.fft.fftfreq(n)
fy,fx=np.meshgrid(f,f,indexing="ij")
r2=fx*fx+fy*fy
dif=coords[:,None,:]-coords[None,:,:]
L=np.ones((3,3))/3
spec=[]
for alpha in [2.,2.5]:
    s=(r2+(2*np.pi/64)**2)**(-alpha/2)*np.exp(-.5**2*r2)
    s=s/s.mean()
    spec.append(s)
def cov_from_spectra(spectra):
    cs=[]
    for s in spectra:
        ac=np.fft.ifft2(s).real
        cs.append(ac[dif[:,:,0]%n,dif[:,:,1]%n]*pad)
    return np.kron(2.8*L,cs[0])+np.kron(.1*(np.eye(3)-L),cs[1])
C0=cov_from_spectra(spec)
A0=C0[np.ix_(ix,ix)]
T0=C0[np.ix_(ix,np.arange(45))]
Es0=np.einsum("oi,ij,oj->o",w,C0,w)
p_all=[]
all_C=[]
spectral_dc=[]
for o in range(32):
    # Upsampling conv2 kernel coordinates by two accounts for conv1 stride.
    expanded=np.zeros((64,9,5))
    expanded[:,::2,::2]=v[:,o]
    vf=np.fft.fft2(expanded,s=(n,n),axes=(-2,-1))
    ps=(np.abs(vf)**2).sum(0)/(v[:,o]**2).sum()
    spectral_dc.append(ps[0,0])
    emphasis=.5+.5*ps
    C=cov_from_spectra([s*emphasis for s in spec])
    all_C.append(C)
    A=C[np.ix_(ix,ix)]; T=C[np.ix_(ix,np.arange(45))]
    H=np.linalg.solve(A,D.T); H=H@np.linalg.inv(D@H)
    base=H@dc[o]
    p=np.linalg.solve(A,T@w[o])
    p+=H@(dc[o]-D@p)
    con=p-base
    es=w[o]@C@w[o]; eb=base@A@base; ec=con@A@con
    scale=np.sqrt(max(es-eb,0)/ec)
    p=base+scale*con
    p_all.append(p)
p=np.array(p_all)
Ep0=np.einsum("oi,ij,oj->o",p,A0,p)
cross=np.einsum("oi,ij,oj->o",p,T0,w)
rho=cross/np.sqrt(Es0*Ep0)
mom=np.kron(np.eye(3),np.stack([coords[:,1],coords[:,0]]))
srcmom=(w@mom.T).reshape(32,3,2).sum(1)
dstmom=(p@mom[:,ix].T).reshape(32,3,2).sum(1)
print("filter: conv2 DC emphasis, local quadratic norm ratio, local kernel correlation, source/new spatial moments")
for o in range(32):
    print(o,round(spectral_dc[o],3),round(float(np.sqrt(Ep0[o]/Es0[o])),3),
          round(float(rho[o]),3),np.round(srcmom[o],3),np.round(dstmom[o],3))
print("Mean relative local discrepancy:",np.mean((Es0+Ep0-2*cross)/Es0))
print("DC max error:",np.max(np.abs(p@D.T-dc)))
print("Maximum weight:",np.max(np.abs(p)))
np.savez("/work/downstream_projection.npz",conv1_w=p.reshape(32,3,3,3),conv1_b=z["conv1_b"])
np.savez("/work/downstream_metrics.npz",C=np.array(all_C),C0=C0,ix=ix)
