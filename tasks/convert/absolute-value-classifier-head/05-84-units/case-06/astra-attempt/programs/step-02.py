# WHY: Analyze only weight geometry and affine-input moments from permitted data summaries.
import numpy as np
from scipy.spatial.distance import cdist
s=np.load('/work/source_data.npz'); t=np.load('/work/stats.npz')
w,b,a,c,lo,hi=[s[k] for k in ['w','b','a','c','lo','hi']]
mu,cov=t['mu'],t['cov']
z=np.c_[w,b]; norms=np.linalg.norm(z,axis=1); u=z/norms[:,None]
D=cdist(u,u); np.fill_diagonal(D,np.inf)
DA=np.sqrt(np.maximum(0,2-2*np.abs(u@u.T))); np.fill_diagonal(DA,np.inf)
wn=np.linalg.norm(w,axis=1); wu=w/wn[:,None]
DW=cdist(wu,wu); np.fill_diagonal(DW,np.inf)
mean=w@mu+b; sd=np.sqrt(np.maximum(0,np.einsum('ij,jk,ik->i',w,cov,w)))
an=np.linalg.norm(a,axis=0)
print(' idx  Wnorm    bias   Anorm   affine_mean   affine_sd   mean/sd    near+,dist  near_abs,dist  near_W,dist')
for i in range(128):
    j=D[i].argmin(); k=DA[i].argmin(); l=DW[i].argmin()
    print(f'{i:3d} {wn[i]:7.3f} {b[i]:8.3f} {an[i]:7.3f} {mean[i]:10.3f} {sd[i]:10.3f} {mean[i]/sd[i]:8.2f}  {j:3d},{D[i,j]:.4f}  {k:3d},{DA[i,k]:.4f}  {l:3d},{DW[i,l]:.4f}')
print('All unique near signed augmented directions <.65:')
for i in range(128):
    for j in range(i+1,128):
        if DA[i,j]<.65:
            ai=a[:,i]*norms[i]; aj=a[:,j]*norms[j]
            print(i,j,'d',round(DA[i,j],5),'sign',int(np.sign(u[i]@u[j])),
                  'outcos',round(ai@aj/(np.linalg.norm(ai)*np.linalg.norm(aj)),5),
                  'sum norm',round(np.linalg.norm(ai+aj),5),
                  'weighted-outnorms',np.round([np.linalg.norm(ai),np.linalg.norm(aj)],5))
