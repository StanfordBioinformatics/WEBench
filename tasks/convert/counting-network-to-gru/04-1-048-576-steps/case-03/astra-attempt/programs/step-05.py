# WHY: Analyze only EXECUTE results; compare outputs and decode returned counter bits.
import numpy as np, json
r=np.load("/work/pass_1.npz")
print("Saved keys:",r.files)
ys,yg=r["source__outputs"],r["answer__outputs"]
err=np.abs(yg-ys)
print("Output maximum:",err.max())
print("Per-output maximum:",err.max(axis=(0,1)))
print("RMS:",np.sqrt(np.mean((yg-ys)**2)))
d=np.load("/work/normalized.npz")
hs=r["source__state"]/d["scales"]
hg=r["answer__state"]
L=json.load(open("/work/gru_layout.json"))
F={int(k):v for k,v in L["F"].items()}
print("FSM state max discrepancy:",max(np.max(np.abs(hs[:,:,s]-hg[:,:,g])) for s,g in F.items()))
for bits,pulse,qsrc,psrc in [
    (L["bits1"],L["p1"],23,41),(L["bits2"],L["p2"],46,8)]:
    q=hg[:,:,bits]@np.array([2.**j for j in range(len(bits))])
    print("Counter",qsrc,"max count discrepancy",np.max(np.abs(q-hs[:,:,qsrc])),
          "pulse discrepancy",np.max(np.abs(hg[:,:,pulse]-hs[:,:,psrc])),
          "count range",(q.min(),q.max()),"pulse count",int(np.sum(hg[:,:,pulse])))
digital=list(F.values())+[L["started"],L["firstpulse"]]+L["bits1"]+[L["p1"]]+L["bits2"]+[L["p2"]]
hd=hg[:,:,digital]
print("Digital entries not exactly zero or one:",np.count_nonzero((hd!=0)&(hd!=1)))
for reg,pl,ph,nl,nh in [
    (L["firstreg"],16,13,7,15),
    (L["reg1"],9,3,47,20),
    (L["reg2"],35,24,19,10)]:
    source_reg=hs[:,:,pl]+hs[:,:,ph]-hs[:,:,nl]-hs[:,:,nh]
    print("Register",reg,"maximum error",
          np.max(np.abs(hg[:,:,reg]/L["scale"]-source_reg)))
print("First register exactly unchanged after loading:",
      np.all(hg[:,2:,L["firstreg"]]==hg[:,1:2,L["firstreg"]]))
