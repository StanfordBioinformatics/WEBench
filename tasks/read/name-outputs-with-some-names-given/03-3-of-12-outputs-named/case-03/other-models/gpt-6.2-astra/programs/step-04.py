# WHY: Precompute fixed probe panels whose differences have interpretable visual causes, without using any network behavior.
import sys,os
sys.path.insert(0,'/work')
from paint import *
folder='/work/panels'
os.makedirs(folder,exist_ok=True)
def panel(name,images):
 a=np.stack(images)
 assert 0<len(a)<=16 and a.shape[1:]==(3,64,64) and np.isfinite(a).all()
 np.save(folder+'/'+name+'.npy',a)
palette=[dark,seal,umber,chestnut,red,apricot,fawn,wheat,cream,ivory,white,grey,slate,blue,C([100,131,67]),C([180,130,126])]
for i in range(4):
 rows=[]
 for col in palette:
  p=cfg(head=col,body=col,ear=col,coat=([.35,.12,.92,.26][i]),earshape=['fold','fold','fluff','point'][i])
  if i==3:
   p=dict(p,cat=True,eye=.128,iris=C([100,154,188]),snout=.41,nose=.14)
  rows.append(render(p,swatch=(col if i==0 else None),seed=71,bg='neutral',yaw=.15))
 panel('material%d'%i,rows)
def variant(name,p,k):
 if k==0:return p
 alt1={
 'bulldog':dict(ear=white,patch=.25,eye_patch=.15,bib=.7),'pit':dict(head=slate,ear=slate,body=slate,muzzle=grey),
 'beagle':dict(head=red,ear=chestnut,body=chestnut,blaze=.4),'birman':dict(ear=slate,muzzle=slate,head=white,body=ivory,mask=.82),
 'setter':dict(ear=chestnut,speck=.73,eye_patch=.36),'havanese':dict(head=ivory,body=cream,muzzle=ivory,ear=fawn,patch=0.,eye_patch=.32),
 'pomeranian':dict(head=cream,muzzle=ivory,body=wheat,ear=wheat),'ragdoll':dict(ear=seal,mask=.91,muzzle=seal,blaze=0.,head=ivory,body=ivory),
 'saint':dict(head=chestnut,body=chestnut,blaze=1.2,ear=dark),'shiba':dict(head=apricot,ear=red,body=red),
 'siamese':dict(ear=umber,muzzle=umber,head=wheat,body=fawn,mask=1.03),'wheaten':dict(head=cream,muzzle=cream,body=cream,ear=wheat)}
 alt2={
 'bulldog':dict(ear=seal,patch=.65,eye_patch=.50),'pit':dict(head=fawn,ear=umber,body=fawn,muzzle=wheat,blaze=0),
 'beagle':dict(head=umber,ear=seal,body=red),'birman':dict(ear=umber,muzzle=umber,body=cream),
 'setter':dict(ear=umber,speck=.65,eye_patch=.66),'havanese':dict(head=slate,body=slate,muzzle=white,ear=dark,patch=.91,eye_patch=.69,blaze=.60,bib=.88),
 'pomeranian':dict(head=red,body=chestnut,ear=chestnut),'ragdoll':dict(ear=fawn,mask=.72,blaze=.91),
 'saint':dict(head=umber,body=red,ear=seal,blaze=.77),'shiba':dict(head=red,body=chestnut,muzzle=cream),
 'siamese':dict(ear=dark,muzzle=dark,head=ivory,body=cream),'wheaten':dict(head=fawn,muzzle=wheat,body=wheat,ear=wheat)}
 return dict(p,**[alt1,alt2][k-1][name])
views=[
 ('neutral',1.0,0.,0.,0.,-.15,False,0),('lawn',1.17,-.16,.065,.06,-.12,False,0),
 ('room',.92,.18,-.075,-.13,-.25,False,0),('garden',.75,.14,.03,-.40,-.33,True,0),
 ('sofa',1.26,-.08,-.04,.07,-.04,False,0),('room',1.30,.22,.035,.12,-.10,False,1),
 ('lawn',.71,-.25,-.03,-.43,-.30,True,1),('neutral',1.11,.05,.09,-.13,-.15,False,2),
 ('sofa',.76,-.13,-.045,-.38,-.40,True,2),('garden',.99,-.12,.03,.07,-.22,False,2)]
for v,(bg,sc,ya,ro,cx,cy,full,alt) in enumerate(views):
 panel('view%02d'%v,[render(variant(n,p,alt),seed=151+v,bg=bg,scale=sc,yaw=ya,roll=ro,cx=cx,cy=cy,full=full) for n,p in looks.items()])
# Controlled feline head: vary mask extent, point darkness, bicolor white V, and length/texture, independently of shape.
for v,(bg,sc,ya,ro,body) in enumerate([('neutral',1.1,.04,-.015,ivory),('room',.93,.13,.03,cream),('sofa',1.28,-.14,.02,white)]):
 rows=[]
 for mask in (.70,1.08):
  for pt in (slate,seal):
   for blaze in (0.,1.28):
    for long in (0,1):
     p=dict(looks['birman'],mask=mask,ear=pt,muzzle=(white if blaze else pt),head=body,body=body,
            blaze=blaze,bib=min(1.,blaze),ruff=.66*long,coat=(.82 if long else .09))
     rows.append(render(p,seed=610+v,bg=bg,scale=sc,yaw=ya,roll=ro))
 panel('point%d'%v,rows)
# White versus golden dog probes: ears and spots, independent of breed shape. 
for v,(bg,sc,ya,ro,col) in enumerate([('neutral',.97,.1,.02,white),('lawn',1.14,-.1,.08,white),
                                      ('room',1.16,.06,-.035,wheat),('garden',1.24,-.15,-.07,cream)]):
 rows=[]
 for earshape in ('rose','long'):
  for ear in (col,dark):
   for speck in (0,1.):
    for shag in (0,1.):
     p=cfg(head=col,body=col,ear=ear,muzzle=col,earshape=earshape,speck=speck,coat=(.92 if shag else .09),
           ruff=shag*.55,rx=.53,ry=.51)
     rows.append(render(p,seed=711+v,bg=bg,scale=sc,yaw=ya,roll=ro))
 panel('dogpattern%d'%v,rows)
# Red/tan dog: toggle contrasting features on the same base color and head.
for v,(bg,sc,ya,basecol) in enumerate([('neutral',1.08,-.08,chestnut),('lawn',1.19,.1,red),('room',1.03,.16,wheat)]):
 rows=[]
 for earshape in ('point','long'):
  for earsdark in (0,1):
   for blaze in (0,1):
    for cheeks in (0,1):
     p=cfg(head=basecol,body=basecol,ear=(seal if earsdark else basecol),earshape=earshape,urajiro=.90*cheeks,blaze=.86*blaze,
           muzzle=(ivory if cheeks or blaze else basecol),bib=(.86 if cheeks or blaze else 0.),coat=.28)
     rows.append(render(p,seed=810+v,bg=bg,scale=sc,yaw=ya))
 panel('reddog%d'%v,rows)
print(os.listdir(folder))
