# WHY: Append piece 3 (statistics accumulation through the exact camera spec, MMSE inverse C_ls, analytic inverse C_ana, candidate construction by weight algebra, eval-file generation) to design.py and verify syntax/content.
piece3 = r'''
if __name__=='__main__':
    rngT=np.random.default_rng(2024)
    P=make_photos(500,rngT)
    print('photos: mean %.3f std %.3f'%(P.mean(),P.std()))
    Sxx=np.zeros((46,46)); Sxz=np.zeros((46,45)); Szz=np.zeros((45,45)); Sxzb=np.zeros((46,45)); Szbzb=np.zeros((45,45))
    rngA=np.random.default_rng(555)
    for rep in range(2):
        for i in range(0,500,100):
            p=P[i:i+100]
            y,u,b=camera(p,rngA,noise=True)
            X=taps_of((y-0.5)/0.25); Z=taps_of((p-0.5)/0.25); Zb=taps_of((b-0.5)/0.25)
            Sxx=Sxx+X@X.T; Sxz=Sxz+X@Z.T; Szz=Szz+Z@Z.T; Sxzb=Sxzb+X@Zb.T; Szbzb=Szbzb+Zb@Zb.T
    Sxx=Sxx/2.0; Sxz=Sxz/2.0; Szz=Szz/2.0; Sxzb=Sxzb/2.0; Szbzb=Szbzb/2.0
    ridge=1e-6*np.trace(Sxx)/46
    C_ls=np.linalg.solve(Sxx+ridge*np.eye(46),Sxz).T
    y,u,b=camera(P[:100],np.random.default_rng(11),noise=True)
    Xa=taps_of((y-0.5)/0.25); Ua=taps_of((u-0.5)/0.25)
    aa=np.zeros(3); bb2=np.zeros(3)
    for c in range(3):
        xs=Xa[c*15:(c+1)*15].ravel(); us=Ua[c*15:(c+1)*15].ravel()
        sol,_,_,_=np.linalg.lstsq(np.stack([xs,np.ones_like(xs)],1),us,rcond=None)
        aa[c]=sol[0]; bb2[c]=sol[1]
    C_ana=np.zeros((45,46))
    T=Kinv@np.diag(aa)
    for pos in range(15):
        for c in range(3):
            for c2 in range(3):
                C_ana[c*15+pos,c2*15+pos]=T[c,c2]
            C_ana[c*15+pos,45]=(Kinv@bb2)[c]
    print('gamma affine: a',aa.round(3),'b',bb2.round(3))
    muZ=Sxz[45,:].copy(); muZb=Sxzb[45,:].copy()
    varZ=np.clip(np.diag(Szz)-muZ**2,1e-9,None); varZb=np.clip(np.diag(Szbzb)-muZb**2,1e-9,None)
    np.savez('/work/design_state.npz',Sxx=Sxx,Sxz=Sxz,Szz=Szz,Sxzb=Sxzb,Szbzb=Szbzb,C_ls=C_ls,C_ana=C_ana,muZ=muZ,muZb=muZb,varZ=varZ,varZb=varZb)
    for lam in [0.0,0.25,0.5,0.75,1.0]:
        for mode in ['m','v']:
            if mode=='v' and lam not in (0.0,0.5,1.0):
                continue
            C=(1-lam)*C_ana+lam*C_ls
            mhat=C@Sxx[:,45]
            if mode=='m':
                g=np.ones(45); mu=(1-lam)*muZb+lam*muZ
            else:
                vhat=np.clip(np.diag(C@Sxx@C.T)-mhat**2,1e-9,None)
                tgt_var=(1-lam)*varZb+lam*varZ
                g=np.clip(np.sqrt(tgt_var/vhat),0.5,3.0)
                mu=(1-lam)*muZb+lam*muZ
            Wc=g[:,None]*C[:,:45]; bc=g*C[:,45]+mu-g*mhat
            W1=S@Wc; b1=Sb+S@bc
            np.savez('/work/cand_l%.2f_%s.npz'%(lam,mode),conv1_w=W1.reshape(32,3,3,5),conv1_b=b1,**base)
            print('cand_l%.2f_%s saved, maxw=%.2f'%(lam,mode,np.abs(W1).max()))
    rngD=np.random.default_rng(31)
    D=make_photos(8,rngD)
    yd,ud,bd=camera(D,np.random.default_rng(41),noise=True)
    np.save('/work/diag_photo8.npy',((D-0.5)/0.25).reshape(8,-1))
    np.save('/work/diag_blur8.npy',((bd-0.5)/0.25).reshape(8,-1))
    yd2,_,_=camera(D,np.random.default_rng(42),noise=False)
    np.save('/work/diag_dcam8.npy',((yd2-0.5)/0.25).reshape(8,-1))
    np.save('/work/diag_ncam8.npy',((yd-0.5)/0.25).reshape(8,-1))
    rngE=np.random.default_rng(77)
    E=make_photos(16,rngE)
    ye,ue,be=camera(E,np.random.default_rng(78),noise=True)
    np.save('/work/eval_photo16.npy',((E-0.5)/0.25).reshape(16,-1))
    np.save('/work/eval_cam16.npy',((ye-0.5)/0.25).reshape(16,-1))
    print('files saved')
'''
src = open('/work/design.py').read() + piece3
open('/work/design.py','w').write(src)
s = open('/work/design.py').read()
compile(s, 'design.py', 'exec')
print('piece3 appended, syntax OK; length', len(s))
