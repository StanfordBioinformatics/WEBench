# WHY: Compare spatial moments and minimum feasible kernel energies, and derive conv2's aggregate spatial weight spectrum.
import numpy as np
z=np.load("/work/source_weights.npz")
geo=np.load("/work/projection_geometry.npz")
coords,ix,pad=geo["coords"],geo["ix"],geo["pad"]
sel=geo["sel"]; D=geo["D"]
w=z["conv1_w"].reshape(32,45)
dc=z["conv1_w"].sum((2,3))
n=256
f=2*np.pi*np.fft.fftfreq(n)
fy,fx=np.meshgrid(f,f,indexing="ij")
r2=fx*fx+fy*fy
dif=coords[:,None,:]-coords[None,:,:]
L=np.ones((3,3))/3
def sp(alpha):
    s=(r2+(2*np.pi/64)**2)**(-alpha/2)*np.exp(-.5**2*r2)
    a=np.fft.ifft2(s).real; a/=a[0,0]
    return a[dif[:,:,0]%n,dif[:,:,1]%n]*pad
C=np.kron(2.8*L,sp(2))+np.kron(.1*(np.eye(3)-L),sp(2.5))
A=C[np.ix_(ix,ix)]; T=C[np.ix_(ix,np.arange(45))]
H=np.linalg.solve(A,D.T); H=H@np.linalg.inv(D@H)
base=dc@H.T
p=np.linalg.solve(A,T@w.T).T
p+=(dc-p@D.T)@H.T
con=p-base
es=np.einsum("oi,ij,oj->o",w,C,w)
eb=np.einsum("oi,ij,oj->o",base,A,base)
ec=np.einsum("oi,ij,oj->o",con,A,con)
p=base+np.sqrt(np.maximum(es-eb,0)/ec)[:,None]*con
mom=np.stack([np.ones(15),coords[:,1],coords[:,0]])
Ms=np.kron(np.eye(3),mom)
Mt=Ms[:,ix]
hm=np.linalg.solve(A,Mt.T); hm=hm@np.linalg.inv(Mt@hm)
pm=(w@Ms.T)@hm.T
em=np.einsum("oi,ij,oj->o",pm,A,pm)
srcmom=(w@Ms.T).reshape(32,3,3).sum(1)
dstmom=(p@Mt.T).reshape(32,3,3).sum(1)
print("Filter: source horizontal/vertical moment; projected moments; minimum energy for all DC/linear moments divided by source")
for i in range(32):
    print(i,np.round(srcmom[i,1:],3),np.round(dstmom[i,1:],3),round(float(em[i]/es[i]),3))
v=z["conv2_w"]
vf=np.fft.fft2(v,s=(128,128),axes=(-2,-1))
ps=(np.abs(vf)**2).sum((0,1))/(v*v).sum()
print("conv2 normalized aggregate power at DC, pi/4 horizontal, pi/2 horizontal, pi horizontal:",
      ps[0,[0,16,32,64]])
print("conv2 normalized aggregate power at DC, pi/4 vertical, pi/2 vertical, pi vertical:",
      ps[[0,16,32,64],0])
np.savez("/work/base_projection.npz",conv1_w=p.reshape(32,3,3,3),conv1_b=z["conv1_b"])
np.savez("/work/nominal_metric.npz",C=C,A=A,T=T,base=base,es=es,eb=eb)
