# WHY: Add noise safety margin, contrast normalization and a small noise-power soft threshold to the analytic first-layer design.
code=open('/work/invert.py').read()
old="corr=(ww@inner.mean(-1))/np.sqrt(v0[:,None]*V)"
new="""cw=np.outer([.23,.54,.23],[.06,.24,.40,.24,.06]).ravel()
flatdirs=np.kron(np.eye(3),cw[None,:])
flatvar=np.einsum('ci,ij,cj->c',flatdirs,Gss0,flatdirs)
corr=(ww@Gps0@flatdirs.T)/np.sqrt(v0[:,None]*flatvar)"""
code=code.replace(old,new)
old="""v1=quad(wp,BB)
        frac.append(np.sqrt(v1/v0[i]))"""
new="""v1=quad(wp,BB)
        firstfrac=min(1,v1/v0[i])
        lam=1.3+3.*(1-firstfrac)
        P=np.linalg.solve(BB+(lam-1)*mqmat(ni),AA.T).T
        wp=wi@P; dp=wdc[i]@P; hp=wp-dp
        v1=quad(wp,BB)
        frac.append(wi@AA@wp/np.sqrt(v1*v0[i]))"""
code=code.replace(old,new)
code=code.replace('boost=np.clip(boost,0,.60)','boost=np.clip(boost,0,1.0)')
code=code.replace('boost*=.90','boost*=.93')
code=code.replace('U.append(wp+boost*detail)','''u=wp+boost*detail
        detail_frac=max(0.,1-quad(wdc[i],Gpp)/v0[i])
        shrink[i]=.62*detail_frac*quad(u,mqmat(ni))/np.sqrt(v0[i])
        U.append(u+.55*shrink[i]/np.sqrt(v0[i])*(u-dp))''')
code=code.replace('U,frac,boost=spatial()', 'shrink=np.zeros(32)\nU,frac,boost=spatial()')
code=code.replace('BY=b+ww@(', 'BY=b-shrink+ww@(')
open('/work/invert2.py','w').write(code)
pre=open('/work/load_design.py').read().replace("'invert'","'invert2'")
open('/work/load2.py','w').write(pre)
exec(pre)
print('shrink',np.round(shrink,3))
print('detail gains',np.round(boost,2))
# DC error expected in a linearized sensor; compare weight sums in the training color metric
dcu=U.reshape(32,3,15).sum(-1)@M-s
print('linearized DC difference lengths in source metric',
      np.round(np.sqrt(np.einsum('ic,cd,id->i',dcu,Cband.sum(0),dcu)),2))
np.savez('/work/spatial.npz',**first())
