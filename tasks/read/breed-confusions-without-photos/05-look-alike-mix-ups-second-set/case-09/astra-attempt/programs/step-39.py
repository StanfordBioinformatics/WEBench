# WHY: Build a fixed factorial canine-head control to disentangle coat palette, fur texture, and geometry.
import numpy as np,json
from scipy.ndimage import gaussian_filter
src=open('/work/portrait_renderer.py').read().split('descs=')[0]
src='\n'.join(l for l in src.splitlines() if 'shutil.copyfile' not in l)
src=src.replace('face=np.clip(face,0,1)','face=FACE.copy(); base=BASE.copy()')
src=src.replace('im=paint(bg,bodyfur,body)','im=paint(bg,BODY,body)')
src=src.replace('im=paint(im,ec,ear)','im=paint(im,EAR,ear)')
src=src.replace("mc=np.array([.80,.77,.69]) if style in [4,5,7] else np.clip(base*1.12,0,1)",
                "mc=MUZZLE.copy()")
exec(src)
palettes=['tricolor','black_white','orange_white','blue_roan','red_roan','solid_black','solid_gold','solid_chocolate']
def fur(r,c,t):
    c=np.asarray(c)
    if t==0:
        q=noise(r,.8)*.045+noise(r,4)*.04
        spec=np.maximum(noise(r,3)-.6,0)*.05
    else:
        q=.18*noise(r,(3,.55))+.07*np.sin(noise(r,1.8)*3)
        spec=np.maximum(noise(r,(3,.5))-.1,0)*.16
    return np.clip(c[None,None,:]*(1+q[:,:,None])+spec[:,:,None],0,1)
images=[];meta=[]
for bg in range(4):
    for shape in range(2):
        for tex in range(2):
            for pal in range(8):
                r=np.random.default_rng(31000+pal*100+tex*10+bg)
                white=fur(r,[.81,.79,.72],tex)
                tan=fur(r,[.64,.36,.16],tex)
                black=fur(r,[.12,.115,.10],tex)
                orange=fur(r,[.72,.40,.16],tex)
                BASE=np.array([.6,.4,.2])
                if pal==0:
                    FACE=tan.copy()
                    blaze=np.exp(-((X-32)/(2.2+np.maximum(Y-25,0)*.20))**2)
                    FACE=paint(FACE,white,blaze*.9)
                    FACE=paint(FACE,black,ellipse(22,18,5,6,2)*.65)
                    EAR=tan*.50
                    BODY=paint(black,white,ellipse(32,55,9,22,2))
                    MUZZLE=np.array([.83,.80,.73])
                elif pal in [1,2,3,4]:
                    colored=black if pal in [1,3] else orange
                    FACE=white.copy()
                    if pal in [3,4]:
                        spots=np.clip((noise(r,.8)+.2)*.65,0,1)
                        FACE=paint(FACE,colored,spots*.72)
                        BODY=paint(white,colored,spots*.80)
                    else:
                        BODY=paint(colored,white,ellipse(32,55,11,24,2))
                    FACE=paint(FACE,colored,ellipse(24,22,7,9,1.5))
                    FACE=paint(FACE,colored,ellipse(39,17,6,8,2)*.8)
                    EAR=colored.copy()
                    MUZZLE=np.array([.81,.79,.72])
                else:
                    c=[[.13,.12,.105],[.75,.50,.23],[.39,.22,.11]][pal-5]
                    FACE=fur(r,c,tex);EAR=fur(r,np.array(c)*.80,tex)
                    BODY=fur(r,np.array(c)*.9,tex)
                    MUZZLE=np.clip(np.array(c)*1.15,0,1)
                    BASE=np.array(c)
                images.append(make(4 if shape==0 else 6,bg))
                meta.append({'palette':palettes[pal],'shape':'long_narrow' if shape==0 else 'round_fluffy',
                             'texture':tex,'background':bg})
images=np.asarray(images)
np.save('/work/canine_controls.npy',images)
json.dump(meta,open('/work/canine_meta.json','w'))
for k in range(8):np.save(f'/work/canine_batch{k}.npy',images[k*16:(k+1)*16])
print("Saved",len(images),"factorial controls, with no network evaluation.")
