# WHY: Prepare fixed structured probes spanning color, contour and texture variations without assigning any training labels.
import numpy as np
from scipy.ndimage import gaussian_filter
from itertools import product
rng=np.random.default_rng(149071)
Y,X=np.mgrid[-1:1:64j,-1:1:64j]
def field(s):
    v=gaussian_filter(rng.normal(size=X.shape),s,mode='reflect')
    return (v-v.mean())/(v.std()+1e-8)
def smooth(v):
    return np.clip(v,0,1)
def rgb(v):
    return np.array(v)[None,None,:]
def blend(im,c,a):
    return im*(1-a[:,:,None])+c*a[:,:,None]
colors=[[.10,.08,.07],[.42,.46,.50],[.90,.88,.84],[.71,.53,.31],[.52,.29,.15],[.27,.26,.26]]
arr=[]
for n,(col,ear,wide,shaggy,pattern) in enumerate(product(range(6),*(range(2),)*4)):
    bg=rgb(rng.uniform([.18,.2,.14],[.7,.78,.7]))*(1+.25*field(5)[:,:,None])+.04*field(1)[:,:,None]
    cx,cy=rng.uniform(-.15,.15),rng.uniform(-.19,.09)
    rx,ry=rng.uniform(.41,.66)*(1+.14*wide),rng.uniform(.41,.63)
    u,v=(X-cx)/rx,(Y-cy)/ry
    f=.50*field(.65)+.34*field(1.7)+.16*field((1.8,.5))
    edge=.05*field(1)+shaggy*(.1*field(.6)+.08*field(2.3))
    coat=rgb(colors[col])*(1+.13*f[:,:,None])+.025*f[:,:,None]
    if pattern:
        accent=rgb([.87,.85,.81] if col in (0,1,4,5) else [.30,.20,.12])
        coat=blend(coat,accent,smooth(5*(field(6)-.45)))
    coat=coat*(1+.10*field(7)[:,:,None]-.12*(u+.3*v)[:,:,None])
    body=smooth(7*(1-(u/(1.13+.15*shaggy))**2-((v-1.55)/1.35)**2+edge))
    im=blend(bg,coat*.91,body)
    # Contrasting ear shapes on both sides.
    for sign in (-1,1):
        z=sign*u
        if ear:
            earshape=np.minimum.reduce([v+1.62, -.26-v, z-.90+.31*(v+1.62), .96+.25*(v+1.62)-z])
            m=smooth(18*(earshape+.3*edge))
        else:
            m=smooth(8*(1-((z-.92+.10*v)/.41)**2-((v+.22)/.74)**2+edge))
        im=blend(im,coat*rng.uniform(.57,.84),m)
    face=smooth(9*(1-(u/(1-.07*smooth(v)))**2-v**2+edge))
    im=blend(im,coat,face)
    # Eye-like spots, muzzle, central tip. Variation is geometric; no probe has a breed label.
    for sign in (-1,1):
        ex,ey=sign*rng.uniform(.38,.52),rng.uniform(-.28,-.15)
        rim=smooth(6*(1-((u-ex)/.237)**2-((v-ey)/.18)**2))
        im=blend(im,.58*coat,rim*.8)
        dark=smooth(5*(1-((u-ex)/.14)**2-((v-ey)/.105)**2))
        im=blend(im,rgb([.075,.059,.047]),dark)
        im=blend(im,rgb([.92,.92,.90]),.85*np.exp(-((u-ex+.045)/.036)**2-((v-ey+.03)/.04)**2))
    muzzle=smooth(5*(1-(u/(.40+.15*wide))**2-((v-.38)/.34)**2+.4*edge))
    im=blend(im,np.clip((.75*coat+.12)*rng.uniform(.7,1.1),0,1),muzzle)
    tip=smooth(8*(1-(u/.19)**2-((v-.25)/.13)**2))
    im=blend(im,rgb([.085,.077,.073]),tip)
    im=blend(im,rgb([.14,.12,.11]),.65*np.exp(-((v-.54-.045*np.cos(7*u))/.035)**2)*np.exp(-(u/.29)**4))
    im=gaussian_filter(im,(.40,.40,0))*rng.uniform(.9,1.06)
    arr.append(((np.clip(im,0,1)-.5)*4).transpose(2,0,1))
arr=np.array(arr)[rng.permutation(len(arr))]
for k in range(6): np.save('/work/shape%02d.npy'%k,arr[16*k:16*(k+1)])
print(arr.shape,arr.min(),arr.max())
