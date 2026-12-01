# WHY: Analytically expand the bounded power law in orthogonal polynomials via beta moments and hypergeometric identities.
code='''
from scipy.special import hyp2f1, poch, gammaln
# q(s)=2[(1+s/2)^gamma - 1], s: standardized pre-gamma signal
lo=-2*M.sum(axis=1); hi=-lo
def coeff(c, mn, vr, kmax=4):
    # Assumed marginal density of the blurred sensor signal on its attainable interval
    a0,b0=lo[c],hi[c]
    width=b0-a0
    t=(mn-a0)/width
    kappa=(mn-a0)*(b0-mn)/vr-1
    alpha=t*kappa; beta=(1-t)*kappa
    assert min(alpha,beta)>0
    # Orthogonal polynomial coefficient via Jacobi Rodrigues formula, boundary terms vanish.
    # integral f(x)*P_n^(beta-1,alpha-1)(2x-1) = 1/n! * B(alpha+n,beta+n)/B(alpha,beta) * E[f^{(n)}]_(alpha+n,beta+n)
    g=gamma[c]
    arr=[]
    for n in range(kmax+1):
        moment=hyp2f1(n-g,alpha+n,alpha+beta+2*n, -width/(2+a0))
        deriv=2*(1+a0/2)**g*(width/(2+a0))**n * (-1)**n*poch(-g,n)*moment
        if n==0: deriv-=2
        # Jacobi squared norm under the beta probability density
        coef=0 if n==0 else n/(alpha+beta+2*n-1)
        # norm^2= (a)_n (b)_n / (n! (a+b)_(n)) * (a+b+n-1)/(a+b+2n-1)
        import math
        fact=math.factorial(n)
        nrm=1 if n==0 else np.sqrt(poch(alpha,n)*poch(beta,n)/(fact*poch(alpha+beta,n))*(1-coef))
        arr.append(deriv*poch(alpha,n)*poch(beta,n)/(fact*poch(alpha+beta,2*n)*nrm))
    return np.array(arr)
def powmean(c,mn,vr,p):
    a0,b0=lo[c],hi[c]; t=(mn-a0)/(b0-a0)
    kappa=(mn-a0)*(b0-mn)/vr-1
    return (1+a0/2)**p*hyp2f1(-p,t*kappa,kappa,-(b0-a0)/(2+a0))
V=np.diag(cu).copy()
def expan(mn,vr):
    cc=np.stack([coeff(c,mn[c],vr[c]) for c in range(3)])
    meanq=cc[:,0]
    D=cc[:,1]/np.sqrt(vr)
    return meanq, D, cc[:,2:]
'''
open('/work/curve.py','w').write(code)
exec(open('/work/metric.py').read());exec(open('/work/spec.py').read());exec(open('/work/grams.py').read());exec(code)
meanq,D,R=expan(msen,V)
print('q mean',meanq,'global slope',D,'scaled residual terms',R/D[:,None],sep='\n')
print('q(s_mean)',2*((1+msen/2)**gamma-1))
print('RGB-space color signature of curvature',np.linalg.solve(M,R/D[:,None]))
print('std of first-order noise in q, sensor-equivalent (incl nonlinear derivative modulation):',np.sqrt(nu*np.array([powmean(c,msen[c],V[c],2*(gamma[c]-1)) for c in range(3)]))*gamma/D)
