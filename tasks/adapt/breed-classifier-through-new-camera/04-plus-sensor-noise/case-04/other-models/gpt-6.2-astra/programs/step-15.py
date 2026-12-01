# WHY: Decompose each camera hinge's affine directions over same-facing conv1 weight tensors, penalizing angular dispersion.
code='''
from scipy.optimize import minimize
qmu=np.outer(qbar,mask).ravel()
Gqq=(Gss0+Gr+mqmat(nueq))*(rep(D)[:,None]*rep(D))+mean_gram(qbar,qbar)
Gc=np.eye(46);Gc[:45,:45]=Gqq+np.outer(qmu,qmu);Gc[:45,45]=Gc[45,:45]=qmu
def make_proxies():
    KW=np.c_[WY,BY]
    nvec=np.sqrt(np.einsum('ij,jk,ik->i',KW,Gc,KW))
    nw=KW/nvec[:,None]
    coefs=np.zeros((3,2,32))
    for c in range(3):
        v=np.zeros(46); v[15*c+7]=1; v[-1]=-qh[c]
        nv=np.sqrt(quad(v,Gc))
        for j,sgn in enumerate([1,-1]):
            direction=sgn*v/nv
            cos=nw@(Gc@direction)
            ind=np.where(cos>.65)[0]
            # Interpolate norm and projection normalization, closer to norm to keep proxy magnitudes calibrated.
            sf=nv/(nvec[ind]*cos[ind]**.35)
            err=KW[ind]*(sf/nv)[:,None]-direction
            E=err@Gc@err.T
            lin=.17*np.diag(E)
            obj=lambda a: .5*a@(E@a)+lin@a
            a=minimize(obj,np.ones(len(ind))/len(ind),jac=lambda a:E@a+lin,bounds=[(0.,1.)]*len(ind),
                       constraints=[dict(type='eq',fun=lambda a:a.sum()-1,jac=lambda a:np.ones_like(a))],
                       method='SLSQP',options={'ftol':1e-12}).x
            coefs[c,j,ind]=a*sf
            print('channel',c,'sign',sgn,'normalized affine error %.3f'%np.sqrt(a@(E@a)), 'cos range',np.round([cos[ind[a>.01]].min(),cos.max()],3),'components (idx, share)',list(zip(ind[a>.03].tolist(),a[a>.03].round(2).tolist())))
    return coefs
coefs=make_proxies()
'''
open('/work/proxy.py','w').write(code)
exec(open('/work/load_design.py').read());exec(code)
