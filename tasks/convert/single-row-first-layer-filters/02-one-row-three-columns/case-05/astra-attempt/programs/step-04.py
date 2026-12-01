# WHY: Examine covariance-weighted filter geometry and downstream spatial mixing;
# these are tensor products only, with no inputs or network evaluations.
import numpy as np
z=np.load("/work/source_weights.npz")
p=np.load("/work/prior_projection.npz")
w=z["conv1_w"].reshape(32,45); k=p["proj"]
G=w@p["cov"]@w.T
T=k@p["V"]@k.T
Cs=G/np.sqrt(np.outer(np.diag(G),np.diag(G)))
Ct=T/np.sqrt(np.outer(np.diag(T),np.diag(T)))
sel=[1,3,5,8,9,12,13,18,20,23,26]
print("Channels:",sel)
print("Source weighted kernel correlations:\n",np.round(Cs[np.ix_(sel,sel)],2))
print("Projected weighted kernel correlations:\n",np.round(Ct[np.ix_(sel,sel)],2))
ev=np.linalg.eigvalsh(G)[::-1]
print("Source kernel covariance eigenvalues:",np.round(ev,4))
print("Cumulative energy:",np.round(np.cumsum(ev)/ev.sum(),3))
c=z["conv2_w"]
norm=np.sqrt((c*c).sum(axis=(0,2,3)))
dc=np.linalg.norm(c.sum(axis=(2,3)),axis=0)
print("channel: conv2 column norm, spatial-DC norm, ratio")
for i in range(32):
    print(i,*np.round([norm[i],dc[i],dc[i]/norm[i]],3))
print("conv2 luminance channels spatial aggregate squared magnitudes:")
for i in sel:
    print(i,np.round(np.sqrt(np.mean(c[:,i]**2,axis=0)),4))
