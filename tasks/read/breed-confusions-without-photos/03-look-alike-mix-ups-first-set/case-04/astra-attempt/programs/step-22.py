# WHY: Construct a fixed coat-texture atlas from general visual knowledge, with matched nuisance variation and no model feedback objective.
import numpy as np, json
from scipy.ndimage import gaussian_filter
from scipy.special import expit
N=128
y,x=np.mgrid[-1:1:complex(N),-1:1:complex(N)]
labels=[
 'ruddy short fine','ruddy ticked','warm gray short fine','silver short fine',
 'gold dark spots','gold rosettes','gray dark spots','bright silver spots',
 'brown long tabby','gray long tabby','brown long fur','gray long fur',
 'broad tricolor patches','smaller tricolor patches','white black ticking','gold wavy fur']
images=[]
for variant in range(8):
    rng=np.random.default_rng(92000+variant)
    angle=[0,.25,-.25,.55,-.55,.9,-.9,1.4][variant]
    X=x*np.cos(angle)+y*np.sin(angle)
    Y=-x*np.sin(angle)+y*np.cos(angle)
    noise=rng.normal(size=(N,N))
    small=gaussian_filter(noise,.45); small/=small.std()
    long=gaussian_filter(noise,(3.5,.35)); long/=long.std()
    coarse=gaussian_filter(noise,9); coarse/=coarse.std()
    bg=np.array([[161,150,131],[117,130,91],[181,179,173],[99,105,113]])[variant%4]
    background=bg[None,None,:]+coarse[:,:,None]*10
    mask=expit((1-(x/.83)**2-((y-.05)/1.03)**2)/.03)
    shade=.88+.15*np.sqrt(np.maximum(0,1-(x/.9)**2-((y-.05)/1.1)**2))-.10*x-.06*y
    brightness=[1,.9,1.1,.95,1.05,.85,1.15,1][variant]
    gold=np.array([181,133,78.]); ruddy=np.array([163,103,53.])
    gray=np.array([155,151,141.]); silver=np.array([189,190,182.])
    def spotfield(rosette=False,bright=False):
        rr=np.random.default_rng(94000+variant)
        marks=np.zeros_like(x)
        for s in range(110 if not rosette else 55):
            cx,cy=rr.uniform(-1,1,2)
            rx=rr.uniform(.019,.055) if not rosette else rr.uniform(.04,.10)
            ry=rx*rr.uniform(.65,1.4)
            r=((X-cx)/rx)**2+((Y-cy)/ry)**2
            q=np.exp(-r*1.5)
            if rosette: q=np.maximum(0,np.exp(-r*.6)-np.exp(-r*3))*1.9
            marks=np.maximum(marks,q)
        return marks
    spots=spotfield(); rings=spotfield(True)
    wave=28*X+2.4*np.sin(9*Y)+.6*np.sin(17*Y)
    stripes=((1+np.cos(wave))/2)**5
    for t in range(16):
        if t==0: tex=ruddy+small[:,:,None]*8
        elif t==1: tex=ruddy+small[:,:,None]*14-8*np.clip(small,0,2)[:,:,None]
        elif t==2: tex=gray+small[:,:,None]*8
        elif t==3: tex=silver+small[:,:,None]*8
        elif t in [4,5,6,7]:
            col=gold if t in [4,5] else gray if t==6 else silver
            mark=rings if t==5 else spots
            tex=(col+small[:,:,None]*8)*(1-.78*mark[:,:,None])
        elif t in [8,9]:
            col=gold*.86 if t==8 else gray
            mark=gaussian_filter(stripes,(1.2,.4))
            tex=(col+long[:,:,None]*16)*(1-.68*mark[:,:,None])
        elif t in [10,11]:
            col=gold*.86 if t==10 else gray
            tex=col+long[:,:,None]*19+small[:,:,None]*3
        elif t in [12,13]:
            # Irregular white, tan and black areas, with two patch scales.
            scale=1 if t==12 else 1.7
            field=np.sin(scale*3.6*X+.6*np.sin(4*Y))+np.cos(scale*3.2*Y+.4*np.sin(5*X))
            w=expit((field+.20)/.07)
            black=expit((np.sin(scale*3.8*X+1)+np.cos(scale*3.1*Y-.6)-.40)/.10)
            tex=np.broadcast_to(np.array([213,208,191.]),(N,N,3)).copy()
            tex=tex*(1-w[:,:,None])+(np.array([151,91,44.])+small[:,:,None]*5)*w[:,:,None]
            tex=tex*(1-black[:,:,None])+(np.array([37,34,29.])+small[:,:,None]*3)*black[:,:,None]
        elif t==14:
            fine=gaussian_filter((small>1.15).astype(float),.4)
            patches=expit((np.sin(3*X)+np.cos(4*Y)-1.25)/.07)
            mark=np.maximum(fine,patches)
            tex=(np.array([220,219,207.])+long[:,:,None]*9)*(1-.83*mark[:,:,None])
        else:
            curl=np.sin(58*X+3*np.sin(14*Y))+long*.7
            tex=gold+curl[:,:,None]*15+small[:,:,None]*3
        tex=tex*shade[:,:,None]*brightness
        if variant<6:
            im=background*(1-mask[:,:,None])+tex*mask[:,:,None]
        else: im=tex
        im=np.clip(gaussian_filter(im,(.45,.45,0)),0,255)
        im=im.reshape(64,2,64,2,3).mean((1,3))
        images.append(im)
images=np.asarray(images,dtype=np.float32)
X=((images/255-.5)/.25).transpose(0,3,1,2).reshape(-1,12288)
for b in range(8): np.save(f'/work/atlas_batch_{b:02d}.npy',X[b*16:(b+1)*16])
np.save('/work/atlas_pixels.npy',images)
json.dump(labels,open('/work/atlas_labels.json','w'))
print("Prepared eight fixed batches, each in this texture order:")
for i,s in enumerate(labels): print(i,s)
