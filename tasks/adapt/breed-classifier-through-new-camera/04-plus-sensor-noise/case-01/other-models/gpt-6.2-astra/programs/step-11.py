# WHY: Calculate analytic camera-curve moments and weight-only DC-direction cosines.
from pathlib import Path
Path('/work/tone.py').write_text(r'''
import numpy as np
from scipy.special import beta as Bfun
from scipy.integrate import quad
# Moments of the specified scalar camera on a bounded beta-distributed irradiance.
def calibrate(W,mu,bl):
    A=W['cam_gain'][0]*W['cam_mix']
    g=W['cam_gamma']
    Z=A@mu
    v=np.diag(A@bl['bb'][:,7,:,7]@A.T)
    rad=2*A.sum(1)
    m=(Z+rad)/(2*rad)
    f=m*(1-m)*(2*rad)**2/v-1
    a,b=m*f,(1-m)*f
    n0,n1=W['cam_noise']
    cal=np.empty((3,3,6))
    for c in range(3):
        for i,(L,H) in enumerate([(0.,1.),(0.,m[c]),(m[c],1.)]):
            def moment(fn):
                def body(t):
                    z=rad[c]*(2*t-1)
                    u=1+z*.5
                    ge=g[c]
                    n2=16*(n0**2+n1**2*(.5+z/4))
                    # Second order propagation of sensor variance through the curve (small Jensen shift).
                    deriv=ge*u**(ge-1)
                    tbar=2*(u**ge-1)+.25*ge*(ge-1)*u**(ge-2)*n2
                    return fn(z,tbar,deriv)*t**(a[c]-1)*(1-t)**(b[c]-1)/Bfun(a[c],b[c])
                return quad(body,L,H,epsabs=2e-10,limit=120)[0]
            mass=moment(lambda z,t,d:1)
            mz=moment(lambda z,t,d:z)/mass
            mt=moment(lambda z,t,d:t)/mass
            vz=moment(lambda z,t,d:(z-mz)**2)/mass
            slope=(moment(lambda z,t,d:(z-mz)*(t-mt))/mass)/vz
            ave_deriv=moment(lambda z,t,d:d)/mass
            nt=moment(lambda z,t,d:d*d*16*(n0**2+n1**2*(.5+z/4)))/mass
            cal[i,c]=[mz,mt,slope,ave_deriv,nt,vz]
    return cal
def aligns(W,bl):
    w=W['conv1_w'].reshape(32,3,15)
    # Alignment with the blurred luminance kernel. Use one common bright/dark regime across colors.
    center=np.einsum('d,dpq->pq',np.ones(3)/3,bl['bd'][:,7,:,:])
    var=np.einsum('icp,cpdq,idq->i',w,bl['dd'],w)
    lumvar=bl['bb'][:,7,:,7].mean()
    return (np.einsum('icp,cp->i',w,center)/np.sqrt(var*lumvar)).clip(-1,1)
''')
import sys
sys.path.insert(0,'/work')
from inverse import *
from tone import *
mu,S,bl,m=setup(W)
cal=calibrate(W,mu,bl)
for name,a in zip(['full','dark','bright'],cal):
    print(name,"zbar, tbar, slope, deriv, noise_y^2, var(z)")
    print(a.round(5))
print('signed alignments',aligns(W,bl).round(2))
