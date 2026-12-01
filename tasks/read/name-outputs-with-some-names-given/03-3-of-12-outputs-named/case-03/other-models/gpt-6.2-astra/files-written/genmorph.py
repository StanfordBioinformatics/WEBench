
from paint3 import *
from pathlib import Path
folder=Path('/work/panels')
morph=[
 dict(rx=.62,ry=.51,p=2.65,ex=.50,earshape='rose',snout=.63,sheight=.42,sy=.50,nose=.23,coat=.13,wrinkle=.95,jaw=.92),
 dict(rx=.445,ry=.58,p=1.95,earshape='long',earsize=1.10,snout=.47,sheight=.37,sy=.52,nose=.19,coat=.39,
      growth=.40,bangs=.25,beard=.20,jaw=.32),
 dict(rx=.51,ry=.46,p=2.1,earshape='fluff',earsiz=1.08,snout=.49,sheight=.34,sy=.43,nose=.175,coat=.86,
      growth=1.30,ruff=.62,bangs=.93,beard=.94),
 dict(rx=.49,ry=.57,p=2.2,earshape='fluff',snout=.56,sheight=.49,sy=.45,nose=.20,coat=.90,
      growth=1.18,ruff=.52,bangs=1.15,beard=1.08)]
def paints(v):
 r=np.random.default_rng(1468+v)
 flecks=soft(.55*noise(r,.8)+.88*noise(r,2.6)+.47*noise(r,5.7)-1.08,.55)
 # Dark-ear ticked coats; lower density on face than on trunk.
 ti=dark if v%2==0 else umber
 pa=seal if v%2==0 else chestnut
 return [
 dict(head=white,body=white,ear=(white if v%2==0 else pa),muzzle=white,
      eye_patch=(.08 if v%2==0 else .78),patch=(.13 if v%2==0 else .45)),
 dict(head=mix(white,ti,.68*flecks),body=mix(white,ti,.94*flecks),ear=ti,muzzle=mix(white,ti,.45*flecks),eye_patch=.51,patch=.68),
 dict(head=(grey if v%2==0 else seal),body=ivory,ear=(slate if v%2==0 else seal),muzzle=ivory,blaze=.51,bib=.58,patch=.78),
 dict(head=(cream if v%2==0 else wheat),body=(cream if v%2==0 else wheat),ear=fawn,muzzle=(cream if v%2==0 else wheat))]
for v,(sc,bg,ya,ro,cx,cy,full) in enumerate([(1.26,'neutral',-.13,.045,.06,-.09,False),
    (.91,'lawn',.20,-.07,-.12,-.21,False),(1.41,'room',.29,-.035,.13,-.10,False),
    (.79,'garden',-.16,.03,-.38,-.32,True)]):
 rows=[]
 for m in morph:
  for pal in paints(v):
   p=cfg(**dict(m,**pal))
   rows.append(render(p,seed=302+v,bg=bg,scale=sc,yaw=ya,roll=ro,cx=cx,cy=cy,full=full))
 np.save(folder/('morphpal%d.npy'%v),np.stack(rows))
