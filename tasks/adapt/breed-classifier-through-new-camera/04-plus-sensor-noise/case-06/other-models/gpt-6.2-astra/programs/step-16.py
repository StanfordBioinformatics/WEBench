# WHY: Align central intensity ramp kernels and the reassigned affine filter to nonnegative combinations of nearby, similarly directed filter tensors.
src=r'''
import numpy as np
from scipy.optimize import nnls
import metric as m,first as f,detail as d,spline as spl
def domains(W,M,wp,bp,ret):
    c=f.build(W,0,1,False); ym=c['muys'][0];k,a,nl,nv=[x[0] for x in c['params']]
    E=np.zeros((m.N,m.N));E[:11,:11]=np.outer(m.bd,m.bd)
    H=np.fft.fft2(np.roll(E,(-5,-5),axis=(0,1))).real
    T=k[:,None]*m.cmix
    PS=np.einsum('ac,cdij,bd->abij',T,M,T,optimize=True)*H**2
    rr=np.fft.ifft2(PS,axes=(-2,-1)).real
    sd=np.sqrt(np.diag(rr[:,:,0,0])); corr=rr/(sd[:,None]*sd[None,:])[:,:,None,None]
    PS+=np.fft.fft2(corr**2,axes=(-2,-1)).real*(nl[:,None]*nl[None,:])[:,:,None,None]
    PS+=np.eye(3)[:,:,None,None]*nv[:,None,None,None]
    # Embed translated coefficient stencils in the union support and build the PSD metric.
    C=np.fft.ifft2(PS,axes=(-2,-1)).real
    ny,nx=7,9
    yy,xx=[z.ravel() for z in np.indices((ny,nx))]
    G=C[:,:,yy[:,None]-yy[None,:],xx[:,None]-xx[None,:]].transpose(0,2,1,3).reshape(3*ny*nx,-1)
    low=np.linalg.cholesky(G)
    def feature(w):
        V=np.zeros((3,ny,nx));V[:,2:5,2:7]=w.reshape(3,3,5)
        return V.ravel()@low
    Wp=wp.reshape(32,3,3,5)
    vec=[];ofs=[];ind=[];means=[]
    for j in ret:
        for dy in [-1,0,1]:
            for dx in [-1,0,1]:
                V=np.zeros((3,ny,nx));y,x=2+2*dy,2+2*dx
                V[:,y:y+3,x:x+5]=Wp[j]
                vec.append(V.ravel()@low)
                means.append(Wp[j].sum(axis=(-2,-1))@ym+bp[j])
                ind.append(j);ofs.append((dy,dx))
    vec=np.asarray(vec);ofs=np.asarray(ofs);ind=np.array(ind);means=np.array(means)
    def align(w,b,fit_bias,ang=.73,shiftpen=.028):
        t=feature(w)
        bm=w.reshape(3,-1).sum(axis=1)@ym+b
        A=np.c_[vec,means*fit_bias];tg=np.r_[t,bm*fit_bias]
        n=np.linalg.norm(A,axis=1); nt=np.linalg.norm(tg)
        A/=n[:,None];tg/=nt;cos=A@tg
        ix=np.where(cos>ang)[0]
        if not len(ix):ix=[np.argmax(cos)]
        p=.15*np.maximum(.005,1-cos[ix])+shiftpen*np.sum(ofs[ix]**2,axis=1)
        q=nnls(np.r_[A[ix].T,np.diag(np.sqrt(p))],np.r_[tg,np.zeros(len(ix))])[0]
        val=q*nt/n[ix]
        # Restore the directional projection lost to a ridge on the blend. It is small for close cones.
        val/=max(.94,min(1.04,q@cos[ix]))
        K=np.zeros((32,3,3));K[ind[ix],1+ofs[ix,0],1+ofs[ix,1]]=val
        bm1=means[ix]@val
        err=np.linalg.norm(val@vec[ix]-t)/np.linalg.norm(t)
        return K,bm1-bm,err
    return align
def maps(W,M,wp,bp,donors=(30,)):
    keep=[i for i in range(32) if i not in donors]
    align=domains(W,M,wp,bp,keep)
    I=np.zeros((32,32,3,3));I[:,:,1,1]=np.eye(32)
    errs=[]
    for j in donors:
        I[j],_,err=align(wp[j],bp[j],1.,.72)
        errs.append(err)
    t0=spl.gamma_splines(len(donors)>1)[0][1]
    Ra=np.zeros((len(donors)+2,32,3,3));newts=[]
    for i,sg in enumerate([-1,1]):
        v=d.rampvectors([(t0,sg)])[0]
        Ra[i],off,err=align(v[:45],v[-1],.24,.76,.024)
        newts.append(t0-off/sg)
        errs.append(err)
    for i,j in enumerate(donors):
        Ra[2+i,j,1,1]=1
    return I,Ra,newts,errs
'''
open('/work/cones.py','w').write(src)
import sys,numpy as np;sys.path.insert(0,'/work')
import metric as m,first as f,detail as d,spline as s,exposure as e,cones
M=m.setup(W,False);c=e.build(W,M);wp,bp,g=d.finish1(c)
I,Ra,th,err=cones.maps(W,M,wp,bp)
print('shifted-kernel relative errors for donor, dim ramp, light ramp',err)
print('central thresholds (encoded camera space)',th)
print('sums of blend weights',Ra[:2].sum(axis=(2,3)).round(3))
