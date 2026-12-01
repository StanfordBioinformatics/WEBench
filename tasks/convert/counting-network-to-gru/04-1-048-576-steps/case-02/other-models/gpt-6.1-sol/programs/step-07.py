# WHY: Analyze EXECUTE results and compare the already-constructed candidate; no weights are fitted or changed.
import numpy as np, json
R=np.load("/work/pass_1.npz")
print("Result keys:",R.files)
ys,yh=R["source__outputs"],R["answer__outputs"]
err=yh-ys
print("Maximum absolute error:",np.max(np.abs(err)))
print("Per output:",np.max(np.abs(err),axis=(0,1)))
print("Per sequence:",np.max(np.abs(err),axis=(1,2)))
print("RMS:",np.sqrt(np.mean(err**2)))
print("Worst index:",np.unravel_index(np.argmax(abs(err)),err.shape))
L=json.load(open("/work/design.json"))
S=np.load("/work/normalized.npz")["scales"]
hs=R["source__state"]/S
hc=R["answer__state"]
print("Automaton maximum discrepancy:",np.max(abs(hc[:,:,:16]-hs[:,:,L["auto"]])))
for c,p,src_c,src_p,m in [
    ("count1","pulse1",33,12,139),
    ("count2","pulse2",27,21,69)
]:
    pulse=hc[:,:,L[p]]
    print(p,"maximum discrepancy",np.max(abs(pulse-hs[:,:,src_p])),
          "pulse counts",np.sum(pulse,axis=1))
    rem=hs[:,:,src_c]-m*hs[:,:,src_p]
    decoded=hc[:,:,L[c]]/L["counter_scale"]
    print(c,"decoded discrepancy range",(decoded-rem).min(),(decoded-rem).max())
for name,expected in [
    ("once",hs[:,:,32]+hs[:,:,1]-hs[:,:,13]-hs[:,:,35]),
    ("hold1",hs[:,:,15]+hs[:,:,38]-hs[:,:,43]-hs[:,:,51]),
    ("hold2",hs[:,:,8]+hs[:,:,29]-hs[:,:,9]-hs[:,:,17])
]:
    print(name,"maximum decoded discrepancy",
          np.max(abs(hc[:,:,L[name]]/L["analogue_scale"]-expected)))
