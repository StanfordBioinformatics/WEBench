# WHY: compare source vs candidate outputs on the 16 validation inputs; also compare measured
# hidden h statistics with the analytic Cov(h) model (diagnostic of Sigma recovery quality).
import numpy as np
p1=np.load('/work/pass_1.npz'); p2=np.load('/work/pass_2.npz')
Ys=np.asarray(p1['source__outputs']); Yc=np.asarray(p2['answer__outputs']); Hh=np.asarray(p1['source__hidden'])
c=np.load('/work/cands.npz'); Eh=c['Eh']; M=c['M96']
print('shapes', Ys.shape, Yc.shape, Hh.shape)
a = Ys.mean(axis=0)
num = ((Yc-Ys)**2).sum(); den = ((Ys-a[None,:])**2).sum()
print('relative squared error (16 pts, mean-subtracted): %.5f'%(num/den))
print('abs output range: %.3g .. %.3g'%(np.abs(Ys).min(), np.abs(Ys).max()))
# analytic vs measured h statistics on these 16 points
print('measured mean(h) vs analytic E[h]: max abs diff %.3g, typical E[h] %.3g'%(
      np.abs(Hh.mean(axis=0)-Eh).max(), Eh.mean()))
Hc = np.cov(Hh.T)
off = ~np.eye(48,dtype=bool)
print('Cov(h): max abs diff measured-vs-analytic %.3g (scale %.3g)'%(np.abs(Hc-M).max(), np.abs(M).max()))
print('rel diff on largest entries: %.3g'%np.abs((Hc-M)[off]/M[off]).min())
