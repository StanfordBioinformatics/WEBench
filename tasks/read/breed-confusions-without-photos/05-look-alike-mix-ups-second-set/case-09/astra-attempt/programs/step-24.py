# WHY: Construct predetermined full-body and factorial material probes using geometry and color knowledge only.
import numpy as np,json
from scipy.ndimage import gaussian_filter,map_coordinates
src=open('/work/portrait_renderer.py').read().split('def make(')[0]
src='\n'.join(l for l in src.splitlines() if 'shutil.copyfile' not in l)
exec(src)
def texture(r,base,pattern,amount=1.):
    base=np.asarray(base)
    n=noise(r,.7); long=noise(r,(4,.6)); coarse=noise(r,3)
    bright=1+.04*n
    if pattern=='short': bright+=.035*noise(r,1.2)
    if pattern=='long': bright+=.18*long+.05*coarse
    if pattern=='curly':
        field=noise(r,1.6)
        bright+=.18*np.sin(field*3)+.08*noise(r,(2,.6))
    if pattern=='tabby':
        bright-=.32*np.clip(np.sin(X*.7+np.sin(Y*.25)+.3*coarse),0,1)
        bright+=.10*long
    if pattern in ['spots','rosettes']:
        for _ in range(130 if pattern=='spots' else 85):
            sx,sy=r.uniform(0,64,2);rad=r.uniform(.45,1.2) if pattern=='spots' else r.uniform(.9,2.2)
            d=np.sqrt(((X-sx)/1.3)**2+(Y-sy)**2)
            a=np.exp(-(d/rad)**2*2) if pattern=='spots' else np.exp(-((d-rad)/.45)**2)
            bright-=r.uniform(.35,.8)*a
    if pattern=='patches':
        bright-=.65*(.5+.5*np.tanh(noise(r,5)*2))
    if pattern=='fine': bright+=.18*noise(r,.4)
    return np.clip(base[None,None,:]*np.clip(1+(bright-1)*amount,.06,1.55)[:,:,None],0,1)
def shadecoat(coat,cx,cy,rx,ry):
    d=((X-cx)/rx)**2+((Y-cy)/ry)**2
    sh=.65+.35*np.sqrt(np.clip(1-d,0,1))+.07*(cx-X)/rx
    return np.clip(coat*sh[:,:,None],0,1)
def putellipse(im,coat,cx,cy,rx,ry,fuzzy=0):
    m=ellipse(cx,cy,rx,ry,1 if fuzzy else .6)
    if fuzzy:
        edge=np.exp(-((np.sqrt(((X-cx)/rx)**2+((Y-cy)/ry)**2)-1)/.10)**2)
        m=np.clip(m+fuzzy*edge*np.sin(X*7+Y*3),0,1)
    return paint(im,shadecoat(coat,cx,cy,rx,ry),m)
def capsule(im,coat,x1,y1,x2,y2,rad):
    vx,vy=x2-x1,y2-y1
    t=np.clip(((X-x1)*vx+(Y-y1)*vy)/(vx*vx+vy*vy),0,1)
    dist=np.sqrt((X-x1-t*vx)**2+(Y-y1-t*vy)**2)
    m=np.clip(rad-dist+.5,0,1)
    return paint(im,coat*(.7+.28*np.sqrt(np.clip(1-(dist/rad)**2,0,1)))[:,:,None],m)
styles=['warm ticked cat','warm rosetted cat','silver spotted cat','long tabby cat',
        'low tricolor hound','medium tricolor hound','curly solid-coated dog','tall speckled dog']
def profile(s,v):
    r=np.random.default_rng(15000+s*100+v);bgid=v%4
    bgbase=np.array([[.43,.46,.40],[.38,.49,.28],[.61,.51,.42],[.42,.46,.50]][bgid])
    bg=bgbase+(.055*noise(r,7)+.015*noise(r,1.5))[:,:,None]
    floor=np.clip((Y-45)/5,0,1)
    bg=bg*(1-floor[:,:,None]*.2)+np.array([.43,.40,.32])*floor[:,:,None]*.2
    pal=(v//4)%4
    if s==0:
        base=np.array([[.62,.38,.18],[.68,.49,.29],[.50,.38,.29],[.66,.40,.28]][pal]);pat='short'
    elif s==1:
        base=np.array([[.72,.53,.30],[.64,.47,.30],[.75,.59,.40],[.54,.49,.42]][pal]);pat='rosettes'
    elif s==2:
        base=np.array([[.64,.64,.61],[.55,.56,.55],[.70,.70,.68],[.56,.47,.33]][pal]);pat='spots'
    elif s==3:
        base=np.array([[.55,.52,.45],[.60,.48,.32],[.58,.58,.55],[.44,.37,.30]][pal]);pat='tabby'
    elif s in [4,5]:
        base=np.array([.67,.40,.20]);pat='short'
    elif s==6:
        base=np.array([[.75,.51,.24],[.13,.12,.105],[.42,.24,.12],[.70,.41,.17]][pal]);pat='curly'
    else:
        base=np.array([.85,.84,.78]);pat='spots'
    coat=texture(r,base,pat)
    if s in [4,5]:
        white=np.array([.88,.85,.77])*(1+.03*noise(r,.8))[:,:,None]
        w=np.clip((Y-32)/4,0,1)
        coat=coat*(1-w[:,:,None])+white*w[:,:,None]
        saddle=ellipse(26,29 if s==5 else 33,16,8,3)
        coat=paint(coat,np.array([.10,.095,.08]),saddle*.92)
    if s==3 and pal in [0,2]:
        chest=ellipse(40,40,7,13,2)
        coat=paint(coat,np.array([.82,.80,.72]),chest*.75)
    if s==7:
        for px,py,rx,ry in [(18,28,6,4),(37,30,5,6)]:
            if pal%2==0: coat=paint(coat,np.array([.15,.14,.12]),ellipse(px,py,rx,ry,1.5)*.9)
    geom=[
      (29,33,16,7,14,47,23,7,7.5),
      (28,33,17,8,13,47,23,7,8),
      (29,32,16,7,15,47,22,7,7.5),
      (28,33,17,9,13,47,23,8,8),
      (28,37,18,9,7,48,27,8,10),
      (28,33,16,8,14,47,23,7.5,8),
      (28,34,15,9,12,47,24,7.5,8),
      (28,29,17,8,19,48,19,6.5,8)]
    bx,by,brx,bry,leg,hx,hy,hrx,hry=geom[s]
    shadow=ellipse(31,55,26,2.8,2)
    im=paint(bg,np.array([.20,.20,.17]),shadow*.35)
    legcoat=coat.copy()
    if s in [4,5,7]: legcoat=np.array([.80,.78,.71])[None,None,:]*(1+.03*noise(r,.6))[:,:,None]
    legwidth=2.3 if s!=3 else 3
    for k,lx in enumerate([bx-11,bx-7,bx+9,bx+13]):
        bottom=by+bry+leg-(k%2)*1.5
        im=capsule(im,legcoat*(.85 if k%2==0 else 1),lx,by+2,lx+(2 if k<2 else -1),bottom,legwidth)
        im=putellipse(im,legcoat,lx+(3 if k<2 else 0),bottom,3.5,1.8)
    # Tail, including characteristic long feathering.
    tailrad=3.2 if s in [3,6,7] else 1.7
    tailpts=[(bx-brx+3,by-2),(9,by-5),(5,by-13 if s<4 else by-9)]
    for p,q in zip(tailpts,tailpts[1:]):
        im=capsule(im,coat,*p,*q,tailrad)
    im=putellipse(im,coat,bx,by,brx,bry,.23 if s in [3,6,7] else 0)
    im=putellipse(im,coat,hx-4,hy+8,7,12,.2 if s in [3,6,7] else 0)
    face=texture(r,base,'long' if s==3 else ('curly' if s==6 else 'short'))
    if s in [1,2]: face=.7*coat+.3*face
    if s in [4,5]:
        blaze=ellipse(hx+4,hy,2,10,1.3)
        face=paint(face,np.array([.83,.81,.73]),blaze*.85)
    if s==7: face=coat.copy()
    im=putellipse(im,face,hx,hy,hrx,hry,.18 if s in [3,6,7] else 0)
    if s<4:
        for ex,tip in [(hx-4,hy-14),(hx+4,hy-13)]:
            ear=poly([(ex-3,hy-4),(ex-.8,tip),(ex+3,hy-5)])
            im=paint(im,face*.75,ear)
            inner=poly([(ex-1.7,hy-5),(ex-.6,tip+2.5),(ex+1.5,hy-5.5)])
            im=paint(im,np.array([.42,.28,.25]),inner*.55)
        muzzle=np.array([.73,.68,.55]) if s<2 else np.array([.78,.76,.69])
        im=putellipse(im,np.broadcast_to(muzzle,(N,N,3)),hx+5,hy+4,4.3,3.4)
        im=paint(im,np.array([.24,.16,.15]),ellipse(hx+7.5,hy+3,1.3,.8,.3))
        im=paint(im,np.array([.10,.09,.07]),ellipse(hx+2.5,hy-2.4,1.8,1.1,.3))
        im=paint(im,np.array([.55,.58,.23]),ellipse(hx+2.8,hy-2.4,1.1,.8,.2))
        im=paint(im,np.array([.035,.035,.025]),ellipse(hx+3,hy-2.4,.4,.75,.2))
        if s!=0:
            for dy in [1,3]:im=line(im,hx-2,hy+dy,hx+3,hy+dy-1,np.array([.20,.18,.14]),.35)
        for dy in [0,2]:
            im=line(im,hx+5,hy+5,hx+13,hy+4+dy,np.array([.75,.74,.67]),.15)
    else:
        mcol=np.array([.84,.81,.73]) if s in [4,5,7] else base
        muzzle=np.broadcast_to(mcol,(N,N,3))*(1+.025*noise(r,.7))[:,:,None]
        im=putellipse(im,muzzle,hx+7,hy+5,6.3 if s!=6 else 5,4.2)
        im=paint(im,np.array([.06,.052,.045]),ellipse(hx+11.5,hy+3.8,2.2,1.9,.4))
        if s==4: ecx,ecy,erx,ery=hx-4,hy+8,4.3,12
        elif s==5: ecx,ecy,erx,ery=hx-4,hy+4.5,4.1,7
        elif s==6: ecx,ecy,erx,ery=hx-5,hy+7,5.2,10
        else: ecx,ecy,erx,ery=hx-4,hy+5,3.8,8
        earbase=base*.55 if s in [6,7] else np.array([.37,.20,.09])
        if s==7: earbase=np.array([.20,.17,.13]) if pal%2==0 else np.array([.38,.24,.13])
        earcoat=texture(r,earbase,'curly' if s==6 else ('long' if s==7 else 'short'),1.3)
        im=putellipse(im,earcoat,ecx,ecy,erx,ery,.3 if s in [6,7] else 0)
        im=paint(im,np.array([.10,.075,.045]),ellipse(hx+3,hy-1,1.6,1.5,.35))
        im=paint(im,np.array([.70,.69,.62]),ellipse(hx+3.4,hy-1.5,.4,.3,.2))
        im=line(im,hx+4,hy+8,hx+10,hy+7.7,np.array([.20,.15,.10]),.3)
    im=np.clip(im+r.normal(0,.005,im.shape),0,1)
    # A predeclared pair of framing scales, with mild translation.
    zoom=[1.,1.08,.94,1.03][v%4]
    coords=[(Y*2-64)/zoom+64+r.uniform(-2,2),(X*2-64)/zoom+64+r.uniform(-2,2)]
    im=np.stack([map_coordinates(im[:,:,c],coords,order=1,mode='nearest') for c in range(3)],axis=-1)
    im=im.reshape(64,2,64,2,3).mean((1,3))
    if v%2:im=im[:,::-1]
    return (im.transpose(2,0,1)*4-2).reshape(-1).astype(np.float32)
imgs=[];meta=[]
for v in range(16):
    for s in range(8):
        imgs.append(profile(s,v));meta.append({'design':s,'description':styles[s],'variant':v,'background':v%4})
imgs=np.array(imgs)
np.save('/work/profile_probes.npy',imgs)
json.dump(meta,open('/work/profile_meta.json','w'))
for k in range(8):np.save(f'/work/profile_batch{k}.npy',imgs[k*16:(k+1)*16])
# Independent factorial material grid: six palettes, eight patterns, two framings.
palettes=[('ruddy',[.64,.38,.19]),('gold',[.76,.55,.29]),('silver',[.63,.64,.61]),
          ('black',[.16,.15,.13]),('chocolate',[.42,.25,.13]),('white',[.88,.86,.79])]
patterns=['short','fine','long','curly','spots','rosettes','tabby','patches']
imgs=[];meta=[]
for frame in range(2):
    for ci,(cn,c) in enumerate(palettes):
        for pi,p in enumerate(patterns):
            r=np.random.default_rng(23000+ci*100+pi)
            mat=texture(r,c,p,1.25)
            if frame:
                bg=np.ones((N,N,3))*.45
                mat=paint(bg,mat,ellipse(32,32,25,29,1))
            im=mat.reshape(64,2,64,2,3).mean((1,3))
            imgs.append((im.transpose(2,0,1)*4-2).reshape(-1).astype(np.float32))
            meta.append({'palette':cn,'pattern':p,'frame':frame})
imgs=np.array(imgs)
np.save('/work/material_probes.npy',imgs)
json.dump(meta,open('/work/material_meta.json','w'))
for k in range(6):np.save(f'/work/material_batch{k}.npy',imgs[k*16:(k+1)*16])
print("Saved 128 full-body probes and 96 factorial material probes.")
