# WHY: Analyze conv4 directional gain across Fourier components of unchanged downstream kernels.
import numpy as np
z=np.load('/work/weights.npz')
F=z['fc2_w']-z['fc2_w'].mean(0); H=z['fc1_w']
C=np.zeros((3,3,96,96))
for g in range(4):
    C[:,:,24*g:24*g+24,24*g:24*g+24]=z['conv4_w'][24*g:24*g+24].transpose(2,3,0,1)
U=z['conv5_w'][:,:,0,:]; V=z['conv6_w'][:,:,:,0]
records=[]
for iy in range(-4,5):
    for ix in range(-4,5):
        wy=iy*np.pi/4; wx=ix*np.pi/4
        uu=U@np.exp(1j*wx*np.arange(-3,4))
        vv=V@np.exp(1j*wy*np.arange(-3,4))
        kk=np.einsum('hwab,h,w->ab',C,np.exp(1j*wy*np.arange(-1,2)),np.exp(1j*wx*np.arange(-1,2)))
        D=F@H@vv@uu
        den=np.sum(np.abs(D)**2,1)
        num=np.real(np.einsum('ij,ij->i',D@kk,np.conj(D)))
        # Regularized dual-class gain, also purely an operator statistic.
        R=D.conj().T@np.linalg.inv(D@D.conj().T+.1*np.mean(den)*np.eye(16))
        dg=np.real(np.diag(D@kk@R)/np.diag(D@R))
        records.append((ix,iy,num,den,dg))
for lo,hi in [(0,0),(1,2),(3,5),(6,10),(11,32),(1,32)]:
    rec=[r for r in records if lo<=r[0]**2+r[1]**2<=hi]
    if not rec: continue
    gain=sum(r[2] for r in rec)/sum(r[3] for r in rec)
    equal=np.mean([r[2]/r[3] for r in rec],0)
    dual=np.mean([r[4] for r in rec],0)
    print("squared radius",lo,hi,"count",len(rec))
    print("weighted gain",np.round(gain,3),"bottom",np.argsort(gain)[:6])
    print("equal gain",np.round(equal,3),"bottom",np.argsort(equal)[:6])
    print("dual gain",np.round(dual,3),"bottom",np.argsort(dual)[:6])
