# WHY: Compare kernel geometry under analytic isotropic smoothness metrics, without constructing inputs or evaluating the network.
import numpy as np
D=np.load("/work/source_weights.npz")
w=D["conv1_w"]
coords=np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
row=np.arange(5,10)
A=np.ones((1,5))
Ccolor=0.90*np.ones((3,3))+0.10*np.eye(3)
wf=w.reshape(32,3,15)
ws=w.sum(axis=2)
N=256
f=2*np.pi*np.fft.fftfreq(N)
fy,fx=np.meshgrid(f,f,indexing="ij")
records={}
for alpha in (2.0,2.5,3.0):
    power=(fx*fx+fy*fy+(2*np.pi/64)**2)**(-alpha/2)
    ac=np.fft.ifft2(power).real
    ac/=ac[0,0]
    delta=coords[:,None,:]-coords[None,:,:]
    C=ac[delta[:,:,0]%N,delta[:,:,1]%N]
    Cr=C[np.ix_(row,row)]
    cross=C[row,:]
    # Minimum metric distance between source and embedded target kernel, with each colour's DC gain fixed.
    KKT=np.block([[Cr,A.T],[A,np.zeros((1,1))]])
    rhs=np.vstack([cross,np.ones((1,15))])
    P=np.linalg.solve(KKT,rhs)[:5,:]
    wp=np.einsum("ij,ocj->oci",P,wf)
    def norm2(z,Q):
        return np.einsum("oci,cd,ij,odj->o",z,Ccolor,Q,z)
    full=norm2(wf,C)
    vs=norm2(ws,Cr)
    vp=norm2(wp,Cr)
    isrc=np.einsum("oci,cd,ij,odj->o",ws,Ccolor,C[row,:],wf)
    iproj=np.einsum("oci,cd,ij,odj->o",wp,Ccolor,C[row,:],wf)
    print("\nalpha",alpha,"adjacent pixel metric",round(ac[0,1],4))
    print("Off-row -> row projection:")
    print(np.round(P[:,:5],3))
    print("filter | source norm | sum/source norm | proj/source norm | sum cosine | proj cosine")
    for o in range(32):
        print(f"{o:2d} {np.sqrt(full[o]):7.3f} {np.sqrt(vs[o]/full[o]):7.3f}",
              f"{np.sqrt(vp[o]/full[o]):7.3f} {isrc[o]/np.sqrt(vs[o]*full[o]):7.3f}",
              f"{iproj[o]/np.sqrt(vp[o]*full[o]):7.3f}")
    records[str(alpha)]=dict(C=C,Cr=Cr,P=P,wp=wp,full=full,vs=vs,vp=vp)
    np.savez(f"/work/metric_{alpha}.npz",**records[str(alpha)])
