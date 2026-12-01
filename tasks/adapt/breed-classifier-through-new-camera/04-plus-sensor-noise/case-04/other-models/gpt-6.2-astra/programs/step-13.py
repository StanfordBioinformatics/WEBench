# WHY: Obtain a two-slope inverse from analytic beta moments of q and |q-q0| on the attainable sensor interval.
code='''
from scipy.special import betainc
def pwr(c,j,g,side):
    # E[z^j * (1+s/2)^g * 1_side], z=(s-lo)/(hi-lo); left denotes s < msen.
    # Binomial expansion about the upper endpoint converges over the whole interval.
    width=hi[c]-lo[c]; t=(msen[c]-lo[c])/width
    kap=(msen[c]-lo[c])*(hi[c]-msen[c])/V[c]-1
    a=t*kap+j; b0=(1-t)*kap; ab=a+b0
    sj=poch(t*kap,j)/poch(kap,j)
    v=(1+hi[c]/2)**g*sj
    L=width/(2+hi[c])
    if side is None:
        return v*hyp2f1(-g,b0,ab,L)
    n=np.arange(360)
    terms=v*np.r_[1,np.cumprod((n[:-1]-g)/(n[:-1]+1)*L*(b0+n[:-1])/(ab+n[:-1]))]
    return np.sum(terms*betainc(a,b0+n,t))
q0=2*((1+msen/2)**gamma-1)
meanq,D,R=expan(msen,V)
Hd=np.zeros(3); habs=np.zeros(3); dhinge=np.zeros(3); varh=np.zeros(3); rem=np.zeros(3)
# r=q-q0, r+=|r|. Build centered psi=|r| - E|r| - d*(q-meanq) so it has no term linear in s.
for c in range(3):
    def moment(j,k,side):
        u=(1+msen[c]/2)**gamma[c]
        import math
        return 2**k*sum(math.comb(k,i)*(-u)**(k-i)*pwr(c,j,i*gamma[c],side) for i in range(k+1))
    abs1=lambda j,k:moment(j,k,None)-2*moment(j,k,'left')
    m0=moment(0,1,None); m2=moment(0,2,None); Q=m2-m0**2
    habs[c]=abs1(0,1)
    # covariance of |r| with s, divided by the covariance of r with s
    dhinge[c]=((hi[c]-lo[c])*abs1(1,1)+(lo[c]-msen[c])*habs[c])/(D[c]*V[c])
    cv=abs1(0,2)-habs[c]*m0
    vabs=m2-habs[c]**2
    vpsi=vabs-2*dhinge[c]*cv+dhinge[c]**2*Q
    varh[c]=vpsi
    # Coefficient of the centered inverse residual -(q-meanq)/D in the pure hinge direction psi
    Hd[c]=-(cv-dhinge[c]*Q)/(D[c]*vpsi)
    rem[c]=Q/D[c]**2-V[c]-Hd[c]**2*vpsi
'''
open('/work/hinge.py','w').write(code)
for fname in ['metric','spec','grams','curve','hinge']:
    exec(open('/work/'+fname+'.py').read())
print('q hinge location',q0,'mean',meanq,'E_abs',habs)
print('hinge linear leakage d',dhinge,'inverse hinge coeff',Hd)
print('slope lower',1/D-Hd*(1+dhinge),'upper',1/D+Hd*(1-dhinge))
print('RMS global affine error',np.sqrt(varh*Hd**2+rem),'two-piece residual',np.sqrt(rem))
print('pivot shift s from msen',((q0-meanq)/D+Hd*(-habs-dhinge*(q0-meanq))))
