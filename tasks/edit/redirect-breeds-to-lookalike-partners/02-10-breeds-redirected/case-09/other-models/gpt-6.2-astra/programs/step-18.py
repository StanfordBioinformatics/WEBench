# WHY: Implement the pair-score fold by directional weight-tensor algebra, with no example-wise targets or behavioral fit.
import sys
sys.path.append('/work')
from pathlib import Path
Path('/work/fold.py').write_text("""
import numpy as np
from math import factorial,comb
from scipy.special import eval_hermitenorm,roots_hermitenorm
from scipy.linalg import solve
from mergegeom import coords,signature

# Scalar coefficients for the specified soft contrast-magnitude function.
# The quadrature is only for 1-D logcosh/tanh, not over network inputs.
zh,wh=roots_hermitenorm(96)
wh=wh/np.sqrt(2*np.pi)
def scalar_coeff(m,s,T,prior,K):
    x=(m+s*zh)/T+prior
    y=T*(np.logaddexp(x,-x)-np.log(2.))
    slope=np.tanh(x)
    basis=np.stack([eval_hermitenorm(i,zh)/np.sqrt(float(factorial(i))) for i in range(K+1)])
    return basis@(wh*y),basis@(wh*slope),wh@((1-slope*slope)/T)

def fold_contrast(B,offset,V,c,temp,prior):
    # B contains incoming normals in the chosen metric. k[l,j] n_j^(tensor l)
    # describes rectifier j to order l; all needed products factor into cosines.
    K=6
    n,k=signature(B,offset,K)
    cor=np.clip(n@n.T,-1.,1.)
    powers=[cor**l for l in range(K+1)]
    Gr=[np.outer(ki,ki)*p for ki,p in zip(k,powers)]
    U=(V*k[1])@n
    s=np.linalg.norm(U)
    d0=c+V@k[0]
    dh=U/max(s,1.e-12)
    rho=n@dh
    fc,sl,sec=scalar_coeff(d0,s,temp,prior,K)
    alpha=sl[0]
    # Base alpha*V carries the signed direction (including its original
    # rectifier detail). The remaining readout chiefly needs the even tensors.
    cross=sum(fc[l]*k[l]*(rho**l) for l in range(2,K+1))
    extra0=0.
    # First-order composition correction for the small non-linear part
    # of the contrast: contract the slope's directional tensors with the
    # contrast's order 2 and 3 tensors. Nothing is evaluated on a photo.
    for j in (1,2,3):
        for l in (2,3):
            for a in range(min(j,l)+1):
                order=j+l-2*a
                coef=comb(j,a)*comb(l,a)*factorial(a)*np.sqrt(factorial(order)/(factorial(j)*factorial(l)))
                z=sl[j]*coef*V*k[l]*(rho**a)
                if order==0:
                    extra0+=z.sum()
                else:
                    cross+=k[order]*(rho**(j-a))*(powers[l-a]@z)
    gram=sum(Gr[1:])
    # Ridge prevents very large coefficients on weak or nearly parallel normals.
    lam=.013*np.mean(np.sum(B*B,axis=1))
    add=solve(gram+lam*np.eye(len(V)),cross,assume_a='pos')
    higher_power=V@sum(Gr[2:])@V
    const=fc[0]+extra0+.5*sec*higher_power
    w=alpha*V+add
    bias=alpha*c+const-alpha*d0-add@k[0]
    # Diagnostic: directional tensor (not logit) statistics for this construction.
    d2=np.sqrt(max(0.,add@Gr[2]@add))
    aligned2=(k[2]*rho**2)@add
    desc=[s,alpha,fc[2],d2,aligned2,np.linalg.norm(add)]
    return w,bias,desc

def edit(W):
    A=W['fc1_w']; F=W['fc2_w']; b=W['fc2_b']; red=W['redirect'].astype(int)
    mu,C=coords(W)
    B=A@np.linalg.cholesky(C); m=W['fc1_b']+A@mu
    norm=lambda a:a/max(np.linalg.norm(a),1e-12)
    n,k=signature(B,m,2); linear=k[1,:,None]*n
    fw=np.zeros_like(F); fb=np.full_like(b,-1000.)
    stats=[]
    for r,t in red:
        av=(F[t]+F[r])*.5; avb=(b[t]+b[r])*.5
        V=(F[t]-F[r])*.5; c=(b[t]-b[r])*.5
        d=norm(V@linear); mid=norm((av-F.mean(0))@linear)
        fw[t]=av; fb[t]=avb
        # Two broad coordinate metrics. The second favors the pair's
        # weight directions, where accurate competition is more important.
        for beta,stretch,p in [(0.,1.08,.22),(1.18,1.36,.78)]:
            Bp=1.07*(B+(stretch-1.)*np.outer(B@d,d))
            mp=m+beta*(B@mid)
            w,bb,desc=fold_contrast(Bp,mp,V,c,1.05,.29)
            fw[t]+=p*w; fb[t]+=p*bb
        stats.append(desc)
    # A shared affine offset does not change the winner of the ten kept
    # scores. With zero mean at least one is nonnegative (in exact arithmetic).
    ts=red[:,1]
    fw[ts]-=fw[ts].mean(0); fb[ts]-=fb[ts].mean()
    return fw,fb,np.array(stats)
""")
import numpy as np
from fold import edit
fw,fb,S=edit(W)
np.savez('/work/answer.npz',new_fc2_w=fw.astype(np.float64),new_fc2_b=fb.astype(np.float64))
t=W['redirect'].astype(int)[:,1]
np.set_printoptions(precision=3,suppress=True,linewidth=150)
print('contrast length, signed coefficient, desired second-order coefficient, added second-order norm, its aligned component, added weight norm (pair-focused metric)')
print(S)
print('active row norms',np.linalg.norm(fw[t],axis=1))
print('active biases',fb[t])
print('largest abs weight',np.abs(fw).max())
