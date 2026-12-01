# WHY: Compute global head margin bounds over a broad spectral slice of the normalized latent domain, allowing variation both in and out of frozen conv6 modes.
import numpy as np,time,sys
from scipy.optimize import linprog
sys.path.insert(0,'/work')
text=open('/work/margins.py').read().replace('def problem(H,F,d,b,cap,bcap=.025):','def smoothprob(H,F,d,b,cap,U,slack,bcap=.025):')
a=text.index('    # Exact affine extrema')
b=text.index('    L-=',a)
text=text[:a]+'''    # Spectral-slice inequalities on s[:128]. Constant and top modes are free.
    Proj=np.eye(m-1)-U@U.T
    P=np.column_stack([np.vstack([Proj,-Proj]),np.zeros(2*(m-1))])
    bound=np.full(2*(m-1),slack/(m-1))
    from scipy.optimize import linprog
    def mn(row):
        res=linprog(row,A_ub=P,b_ub=bound,A_eq=np.ones((1,m)),b_eq=[1.],bounds=list(zip(np.zeros(m),hi)),method='highs')
        assert res.success
        return res.fun
    L=np.array([mn(row) for row in A]); R=np.array([-mn(-row) for row in A])
'''+text[b:]
text=text.replace("base=LinearConstraint",'''C=np.vstack([C,np.column_stack([P,np.zeros((len(P),2*n+1))])])
    chi=np.r_[chi,bound]; clo=np.r_[clo,np.full(len(P),-np.inf)]
    base=LinearConstraint''')
open('/work/smoothmargin.py','w').write(text)
from smoothmargin import smoothprob
C=W['conv6_w'].reshape(128,128,7).sum(2)
C=C/np.linalg.norm(C,axis=1,keepdims=True); C-=C.mean(0)
uu=np.linalg.svd(C,full_matrices=False)[0][:,:12]; U=np.linalg.qr(np.column_stack([np.ones(128),uu]))[0]
start=time.time()
solve=smoothprob(W['fc1_w'],W['fc2_w'],W['fc1_b'],W['fc2_b'],4/128,U,.5)
for c in [0,3,10,2,4,7,5,6,11]:
    t=time.time(); lo,hi=solve(c,integer=True,limit=10)
    print(c,'margin x1000 feasible / upper',np.round(np.array([lo,hi])*1000,1))
print('total time',round(time.time()-start,1))
