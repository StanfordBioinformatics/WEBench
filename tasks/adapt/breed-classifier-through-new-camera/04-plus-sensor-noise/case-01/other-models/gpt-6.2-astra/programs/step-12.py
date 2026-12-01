# WHY: Construct the analytically camera-corrected conv1 bank and inspect its kernel and noise scales.
from pathlib import Path
Path('/work/design.py').write_text(r'''
import numpy as np
from inverse import setup, ip
from prior import ry,rx
from tone import calibrate,aligns
def design(W):
    mu,S,bl,m=setup(W)
    w=W['conv1_w'].reshape(32,45)
    dc=w.reshape(32,3,15).sum(2)
    wf=np.broadcast_to(dc[:,:,None]/15,(32,3,15)).reshape(32,45)
    wh=w-wf
    A=W['cam_gain'][0]*W['cam_mix']
    # Exact DC constraint, protecting responses to extended flat-colored parts.
    B=np.kron(A,np.ones((15,1)))
    cal=calibrate(W,mu,bl)
    rho=aligns(W,bl)
    vs=ip(w,m['SS'],w)
    vh=ip(wh,m['SS'],wh)
    vf=ip(wf,m['SS'],wf)
    ps=lambda j: ((2*np.arange(32)[:,None]+j>=0)&(2*np.arange(32)[:,None]+j<64)).mean(0)
    valid=ps(ry)*ps(rx)
    cov_z=A@bl['bb'][:,7,:,7]@A.T
    l=np.linalg.eigh(cov_z)[1][:,-1]
    proj=l[:,None]*l
    res,bi=[],[]
    ds=[]
    lin=[]; noise_maps=[]; Ds=[]; Dds=[]
    for i in range(32):
        R=abs(rho[i]); Rd=R*(.48+.52*R)
        side=cal[1 if rho[i]<0 else 2]; base=cal[0]
        mean=(1-R)*base+R*side
        mz,mt=mean[:,0],mean[:,1]
        sec=base[:,2]+Rd*(side[:,2]-base[:,2])
        # Relative fluctuations in irradiance include a luminance swing and smaller differential colors.
        deriv=.55*sec+.45*mean[:,3]
        F=np.diag(deriv)+np.diag(sec-deriv)@proj
        Fd=np.diag(deriv)
        Fi=np.linalg.inv(F)
        Fdi=np.linalg.inv(Fd)
        nt=mean[:,4]
        def pull(ker,target,Qinv):
            N=Qinv@np.diag(nt)@Qinv.T
            G=m['ZZ0']+np.kron(N,np.diag(valid))
            z=np.linalg.solve(G,m['ZS']@ker)
            P=np.linalg.solve(G,B)
            z+=P@np.linalg.solve(B.T@P,target-z@B)
            return z
        kf=pull(wf[i],dc[i],Fi)
        kh=pull(wh[i],np.zeros(3),Fdi)
        # Restore detail mostly in the signal, not the independent camera noise.
        h0=np.sqrt(vh[i]/max(kh@m['ZZ0']@kh,1.e-12))
        gain=h0.clip(.9,1.65)**.94
        fy=Fi.T@kf.reshape(3,15)
        hy=Fdi.T@kh.reshape(3,15)
        n=np.sqrt(np.sum(nt[:,None]*valid*(fy+gain*hy)**2))
        # Soft threshold from the RMS broadening expected in relatively smooth regions.
        smooth=np.sqrt(vf[i]+.30**2*vh[i])
        tau=.82*(np.sqrt(n*n+smooth*smooth)-smooth)
        gain*=1+tau/(1.65*np.sqrt(vs[i]))
        weights=fy+gain*hy
        # Zero-DC detail is insensitive to the per-channel offset in the tone map.
        b=W['conv1_b'][i]+kf.reshape(3,-1).sum(1)@(mz-Fi@mt)-tau
        res.append(weights.reshape(3,3,5)); bi.append(b)
        lin.append((kf+gain*kh).reshape(3,3,5)); noise_maps.append(nt)
        Ds.append(F); Dds.append(Fd)
        z=(kf+gain*kh)
        ds.append([R,h0,gain,tau,n,
                  np.sqrt((z@m['ZZ0']@z+n*n)/vs[i]),
                  np.linalg.norm(weights)])
    out={k:np.array(x,dtype=np.float64) for k,x in W.items() if not k.startswith('cam_')}
    out.update(conv1_w=np.array(res),conv1_b=np.array(bi))
    more=dict(lin=np.array(lin),nt=np.array(noise_maps),F=np.array(Ds),Fd=np.array(Dds),cal=cal,
              table=np.array(ds))
    return out,more
''')
import sys
sys.path.insert(0,'/work')
from design import *
out,info=design(W)
np.savez('/work/first.npz',**out)
print("i |DC align| inv-detail ratio  detail gain  threshold  noise-rms  total-norm-ratio  new-L2-norm")
for i,row in enumerate(info['table']):
    print(i,*row.round(3))
