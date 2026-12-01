# WHY: Extend the weight-only tensor factorization to the independently editable convolution biases.
from pathlib import Path
s=Path('/work/affine_tensor.py').read_text()
s=s.replace('class AffineTensor:', 'class AffineFree:')
s=s.replace('ridge=8e-5,degree=12):','ridge=8e-5,degree=12,bias_penalty=.002):')
s=s.replace('self.nr=G.shape[0]; self.n=G.shape[2]; self.k=28',
            'self.nr=G.shape[0]; self.n=G.shape[2]; self.k=28\n        self.bias_penalty=bias_penalty')
s=s.replace('X=x.reshape(self.k,self.n)','X=x[:self.k*self.n].reshape(self.k,self.n)')
s=s.replace('beta=self.B@P.T','extra=x[self.k*self.n:]\n        beta=self.B@P.T+extra[None,:]')
s=s.replace('loss=self.total-np.sum(D*C)','loss=self.total-np.sum(D*C)+self.bias_penalty*np.sum(extra**2)')
s=s.replace('return loss,gx.ravel()',
            'gextra=br.mean(0)+2*self.bias_penalty*extra\n        return loss,np.concatenate([gx.ravel(),gextra])')
s=s.replace('def optimize(self,P,maxiter=700):\n        return minimize(self.calc,(P@self.root).ravel(),jac=True,method=\'L-BFGS-B\',',
            'def optimize(self,P,maxiter=700,extra=None):\n        if extra is None: extra=np.zeros(self.k)\n        x0=np.concatenate([(P@self.root).ravel(),extra])\n        return minimize(self.calc,x0,jac=True,method=\'L-BFGS-B\',')
s=s.replace('conv6_b=(P@b).astype(np.float64)',
            'conv6_b=(P@b+x[self.k*self.n:]).astype(np.float64)')
Path('/work/affine_free.py').write_text(s)
import sys, numpy as np
sys.path.insert(0,'/work')
from affine_free import AffineFree
D=np.load('/work/tensor_source.npz'); M=np.load('/work/pool_metric.npz')
R=np.load('/work/path_metric.npz')['R']
obj=AffineFree(M['G'],M['B'],M['rh'],M['wh'],R@D['F'])
P=np.load('/work/final_solution.npz')['P']
x=np.concatenate([(P@obj.root).ravel(),np.zeros(28)])
f,g=obj.calc(x)
rng=np.random.default_rng(184)
for which in ['all','bias']:
    v=rng.normal(size=x.shape)
    if which=='bias': v[:28*128]=0
    v/=np.linalg.norm(v)
    eps=1e-5
    fd=(obj.calc(x+eps*v,False)[0]-obj.calc(x-eps*v,False)[0])/(2*eps)
    print(which,'gradient check',fd,g@v,'error',abs(fd-g@v))
print('initial objective',f,'bias gradient norm',np.linalg.norm(g[-28:]))
