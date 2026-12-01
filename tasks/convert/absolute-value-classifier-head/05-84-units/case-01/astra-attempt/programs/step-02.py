# WHY: Identify weight-level split/cancellation structure and affine-like units using moments and bounds.
import numpy as np
z=np.load('/work/source_arrays.npz'); m=np.load('/work/moments.npz'); t=np.load('/work/inspection.npz')
w,b,a=[z[k] for k in ('src_W','src_b','src_A')]
wn=np.linalg.norm(w,axis=1); an=np.linalg.norm(a,axis=0)
u=np.column_stack([w,b]); u/=np.linalg.norm(u,axis=1)[:,None]
cor=u@u.T; np.fill_diagonal(cor,0)
wc=w@w.T/(wn[:,None]*wn[None,:]); np.fill_diagonal(wc,0)
print(' i    |w|      b      |a|    a*w      mean/sd     bounds       nearest i,cos(hom), cos(w)')
for i in range(128):
    j=np.argmax(np.abs(cor[i]))
    print(f'{i:3} {wn[i]:7.3f} {b[i]:8.3f} {an[i]:7.4f} {an[i]*wn[i]:7.4f} {t["mean"][i]/t["sd"][i]:9.3f} [{t["lb"][i]:7.1f},{t["ub"][i]:7.1f}] {j:3},{cor[i,j]:+.7f},{wc[i,j]:+.7f}')
print('Near pairs: output cos; relative cancellation of absolute-value coefficients')
for i in range(128):
 for j in range(i+1,128):
  if abs(cor[i,j])>.9998:
   ai=a[:,i]*wn[i]; aj=a[:,j]*wn[j]
   print(i,j,'wcos',wc[i,j],'Acos',ai@aj/np.linalg.norm(ai)/np.linalg.norm(aj),
         'sum',np.linalg.norm(ai+aj),'difference',np.linalg.norm(ai-aj))
print('A@W singular values',np.linalg.svd(a@w,compute_uv=False))
