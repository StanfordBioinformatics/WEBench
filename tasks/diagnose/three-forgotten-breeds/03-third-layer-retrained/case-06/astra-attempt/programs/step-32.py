# WHY: Apply predetermined, image-only fur and coat-detail transformations to all breeds equally.
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
A=np.load('/work/portraits.npy')
coats=np.array([[.81,.76,.64],[.57,.33,.16],[.37,.40,.43],[.66,.47,.29],
 [.63,.40,.20],[.78,.76,.70],[.44,.43,.40],[.58,.39,.18],
 [.11,.10,.09],[.10,.11,.11],[.79,.51,.23],[.72,.62,.43],
 [.37,.40,.43],[.87,.86,.80],[.65,.53,.47],[.73,.60,.37]])
cats={0,2,12,14}; fluffy={0,4,6,7,9,10,13,15}
yy,xx=np.mgrid[:64,:64]
out=[]
for rep in range(16):
    for j in range(16):
        r=np.random.default_rng(30000+1000*j+rep)
        cx=32+r.uniform(-4,4); sx=r.uniform(.88,1.12)
        cy=31+r.uniform(-3,3); sy=r.uniform(.90,1.12)
        X=(xx-cx)/sx;Y=(yy-cy)/sy
        if rep%2: X=X[:,::-1];Y=Y[:,::-1]
        im=np.transpose(A[16*rep+j],(1,2,0))*.25+.5
        r=np.random.default_rng(471100+100*j+rep)
        angle=np.arctan2(Y+2,X)
        radius=np.hypot(X,Y+2)
        tex=r.normal(size=(128,256))
        tex=gaussian_filter(tex,(3.3,.50))
        tex/=tex.std()
        coords=[radius*3+7*np.sin(angle*3), (angle+np.pi)*38+2*np.sin(radius*.3)]
        hair=map_coordinates(tex,coords,order=1,mode='wrap')
        clump=gaussian_filter(r.normal(size=(64,64)),1.5)
        clump/=clump.std()
        width=15.2 if j in cats else (15. if j in {6,10,11,13} else 13.2)
        height=15.5 if j in cats else (14.4 if j in {1,11} else 17.)
        rho=np.sqrt((X/width)**2+(Y/height)**2)
        body=np.clip((1-(X/23)**2-((Y-28)/24)**2)*8,0,1)
        head=np.clip((1.12-rho)*8,0,1)
        mask=np.maximum(body,head)
        eyehole=np.exp(-((np.abs(X)-6.2)/3.3)**4-((Y+3.5)/2.8)**4)
        nosehole=np.exp(-(X/4)**4-((Y-7)/3.7)**4)
        mask*=1-np.maximum(eyehole,nosehole)
        strength=[.09,.14,.20,.27][rep%4]
        if j not in fluffy: strength*=.65
        if j==14: strength*=.18
        detail=strength*(.65*hair+.35*clump)
        im*=np.clip(1+detail[:,:,None]*mask[:,:,None],.35,1.6)
        # Fixed breed-appropriate long-coat ruffs and pale guard hairs.
        if j in fluffy:
            fringe=np.clip(1-np.abs(rho-1.02)/.18,0,1)
            strand=np.clip(.5+.45*hair,0,1)*fringe
            strand*=1-np.clip((-Y-6)/15,0,1)
            shade=.88-.14*X/30
            color=coats[j][None,None,:]*shade[:,:,None]
            if j==0:
                color=np.broadcast_to(np.array([.81,.76,.65]),im.shape)
            if j==6:
                color=np.broadcast_to(np.array([.66,.65,.59]),im.shape)
            im=im*(1-strand[:,:,None]*.65)+color*strand[:,:,None]*.65
        if j==6:
            for sign in [-1,1]:
                ring=np.exp(-((np.hypot((X-sign*6.2)/1.2,Y+3.5)-3.7)/1.0)**2)
                ring*=.65
                im=im*(1-ring[:,:,None])+np.array([.70,.69,.63])*ring[:,:,None]
        if j==15:
            beard=np.clip((Y-2)/9,0,1)*np.clip((13-np.abs(X))/4,0,1)*head
            im+=beard[:,:,None]*(.07*hair[:,:,None])
        im=gaussian_filter(im,([.2,.35,.5,.7][rep//4],[.2,.35,.5,.7][rep//4],0))
        out.append(np.transpose((np.clip(im,0,1)-.5)/.25,(2,0,1)))
out=np.array(out,dtype=np.float32)
np.save('/work/haired.npy',out)
for b in range(16): np.save(f'/work/haired_{b:02d}.npy',out[16*b:16*(b+1)])
print(out.shape, out.min(),out.max())
