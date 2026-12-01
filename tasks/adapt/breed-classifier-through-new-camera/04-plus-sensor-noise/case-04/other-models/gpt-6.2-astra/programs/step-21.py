# WHY: Assemble a conv1/conv2 design carrying the low-frequency inverse-gamma hinge via aligned rectifiers and folding the correction into conv2's allowed support.
c=open('/work/invert2.py').read()
c=c.replace('Gr=gram(Sr,0)','''Gr=gram(Sr,0)
passband=((1+np.cos(xx))*(1+np.cos(yy))/4)**2
Guncurve=gram(Sr*(1-.47*passband[:,:,None,None]),0)''')
c=c.replace('tau*=.87','tau*=1.0')
c=c.replace('Gss0+mqmat(ni)+Gr*(rep(tau)','Gss0+mqmat(ni)+Guncurve*(rep(tau)')
open('/work/invert3.py','w').write(c)
pre=open('/work/load2.py').read().replace("'invert2'","'invert3'")
open('/work/load3.py','w').write(pre)
code='''
# Correction: ReLU(z)=(z+|z|)/2. Carry the missed linear half of the hinge term
# downstream, with a taper for filters that already used a one-sided slope.
# Dampen the carry for the angular spread of the proxy directions.
L=(1-dhinge[:,None])*coefs[:,0]+(1+dhinge[:,None])*coefs[:,1]
# Center through bias-coordinate and norm matching of proxy vs target affine tensors.
KW=np.c_[WY,BY]
lens=np.sqrt(np.einsum('ij,jk,ik->i',KW,Gc,KW))
dcKW=KW@Gc[:,-1]
m0=habs+dhinge*(qh-qbar)
mproxy=np.zeros(3)
for c in range(3):
    targ=np.zeros(46); targ[c*15+7]=1; targ[-1]=-qh[c]
    lensratio=lens/np.sqrt(quad(targ,Gc))
    mproxy[c]=.5*L[c]@(dcKW+lensratio*habs[c])
# Mix these nearly equal ways of centering to allow for differences in absolute-value shape.
mproxy=.8*mproxy+.2*m0
# Resample the conv1 offsets onto the stride-2 proxy lattice, preserving DC and first spatial moments.
py=np.maximum(0,1-abs(np.arange(-1,2)[:,None]/2-np.arange(-1,2)[None,:]))
px=np.maximum(0,1-abs(np.arange(-2,3)[:,None]/2-np.arange(-1,2)[None,:]))
carry=U.reshape(32,3,3,5)*(.41*tap*Hd)[:,:,None,None]
E=np.einsum('icyx,yp,xq->icpq',carry,py,px)
def do_carry(w2):
    # Compose conv2 with E: w2[o,i,y,x] E[i,c,p,q] to a sensor-hinge coefficient.
    # A shift outside conv2's available footprint is folded to the nearest supported offset.
    T=np.zeros((64,3,5,3))
    prod=np.einsum('oiyx,icpq->ocyxpq',w2,E,optimize=True)
    for y in range(5):
        for x in range(3):
            for p in range(3):
                for q in range(3):
                    T[:,:,min(4,max(0,y+p-1)),min(2,max(0,x+q-1))]+=prod[:,:,y,x,p,q]
    delta=np.einsum('ocyx,cj->ojyx',T,L)
    mask2y=np.mean((np.arange(0,32,2)[:,None]+np.arange(-2,3)[None,:]>=0)&(np.arange(0,32,2)[:,None]+np.arange(-2,3)[None,:]<32),0)
    mask2x=np.mean((np.arange(0,32,2)[:,None]+np.arange(-1,2)[None,:]>=0)&(np.arange(0,32,2)[:,None]+np.arange(-1,2)[None,:]<32),0)
    off=-np.einsum('ocyx,c,y,x->o',T,mproxy,mask2y,mask2x)
    return delta,off
delta,off=do_carry(W['conv2_w'])
def design():
    a=first()
    a['conv2_w']+=delta
    a['conv2_b']+=off
    return a
'''
open('/work/carry.py','w').write(code)
exec(pre);exec(open('/work/proxy.py').read());exec(code)
a=design()
np.savez('/work/answer.npz',**a)
print('centered hinge constants (scalar and proxy)',m0,mproxy)
print('conv2 correction: relative weight norm',np.linalg.norm(delta)/np.linalg.norm(W['conv2_w']),'bias shift RMS, max abs',np.sqrt((off**2).mean()),np.abs(off).max())
print('all candidate tensors finite',all(np.isfinite(v).all() for v in a.values()))
