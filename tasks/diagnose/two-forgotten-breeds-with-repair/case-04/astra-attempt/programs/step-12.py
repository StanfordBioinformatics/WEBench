# WHY: Quantify analytic head edits and affine-coefficient compensation without evaluating any network.
import numpy as np
z=np.load('/work/original.npz')
np.set_printoptions(precision=5,suppress=True,linewidth=180)
# Estimate a common folded-BN coefficient and offset from an unchanged layer.
def folded_relation(layer,n):
    u=z[f'conv{layer}_w']; kh,kw=u.shape[2:]
    dil=2 if layer==3 else 1
    cov=np.outer(1-np.abs((np.arange(kh)-kh//2)*dil)/n,
                 1-np.abs((np.arange(kw)-kw//2)*dil)/n)
    s=np.einsum('oihw,hw->o',u,cov)
    coeff=np.linalg.lstsq(np.c_[s,np.ones(len(s))],-z[f'conv{layer}_b'],rcond=None)[0]
    return coeff
rel={l:folded_relation(l,n) for l,n in [(2,32),(3,16),(4,8),(6,8)]}
mu4=rel[4][0]+.10
beta5=-np.mean([rel[l][1] for l in [2,3,4]])
mu5=rel[6][0]
print("relations",rel,"mu4 prior",mu4,"beta5 prior",beta5,"mu5 prior",mu5)
cover=np.array([5,6,7,8,7,6,5])/8
U=z['conv5_w'].reshape(128,-1);b5=z['conv5_b']
C=np.einsum('oik,k->oi',z['conv6_w'][:,:,:,0],cover)
A=z['fc1_w'];F=z['fc2_w'];Fc=F-F.mean(0);K=A@C;M=K@U
p=np.tile(cover,96);r=b5+mu4*(U@p)-beta5;e=p/(mu4*(p@p))
rho=Fc@K@r
print("class shift coefficients",rho,"lowest two",np.argsort(rho)[:2])
# Affine surrogate coefficients use a fixed half-slope per ReLU.
# These are coefficient-tensor products, not evaluations on an image or hidden input.
q_linear=.125*K@b5+.25*A@z['conv6_b']+.5*z['fc1_b']
q_bn=q_linear+.25*K@np.full(128,mu5-.5*beta5)+.5*A@np.full(128,.4)+np.full(128,.4)
print("coefficient vector norms",np.linalg.norm(q_linear),np.linalg.norm(q_bn))
for lam in [.01,.02,.03,.05,.1,.2,.3]:
    v=np.linalg.solve(M@M.T+lam*np.eye(128),M@e)
    df=-np.outer(rho,v)
    ff=F+df
    db0=-df@q_linear
    db1=-df@q_bn
    print("ridge",lam,"dF norm",np.linalg.norm(df),"new row norms",np.linalg.norm(ff,axis=1))
    print("  bias compensation linear",db0)
    print("  bias compensation BN-prior",db1)
    print("  correction/head row cosine",np.sum(df*Fc,axis=1)/(np.linalg.norm(df,axis=1)*np.linalg.norm(Fc,axis=1)))
np.savez('/work/repair_coefficients.npz',U=U,C=C,A=A,K=K,M=M,p=p,r=r,e=e,rho=rho,
         q_linear=q_linear,q_bn=q_bn,mu4=mu4,beta5=beta5,mu5=mu5)
