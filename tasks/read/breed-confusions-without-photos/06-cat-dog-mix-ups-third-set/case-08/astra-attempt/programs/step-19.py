# WHY: State a finite bank of cycle-map hypotheses and build a second, fixed procedural design from breed appearance; neither is optimized against network behavior.
import numpy as np
from pathlib import Path
base_maps=[
    [1,0,3,2,4,5,6,7],  # two swaps in the first four breeds
    [2,3,0,1,4,5,6,7],  # alternative two swaps
    [2,0,3,1,4,5,6,7],  # alternating four-cycle
    [1,3,0,2,4,5,6,7],  # opposite alternating four-cycle
]
candidates=[]
for f0 in base_maps:
    for swap46 in [False,True]:
        for swap57 in [False,True]:
            f=np.array(f0)
            if swap46: f[4],f[6]=6,4
            if swap57: f[5],f[7]=7,5
            candidates.append(f)
np.save("/work/fixed_map_hypotheses.npy",np.array(candidates))
src=Path("/work/fixed_renderer.py").read_text()
src=src[:src.index('if __name__=="__main__":')]
src=src.replace("730019+10000*j+100*kind+rep","931027+10000*j+100*kind+rep")
old="    base=base+rng.uniform(-.035,.035,3)"
new=r'''
    palettes={
      0:[[.58,.29,.12],[.65,.31,.12],[.54,.28,.13],[.72,.38,.16],
         [.48,.29,.18],[.61,.34,.17],[.58,.32,.17],[.64,.35,.15],
         [.54,.29,.13],[.66,.37,.19],[.45,.43,.40],[.57,.29,.12],
         [.65,.32,.11],[.68,.42,.22],[.60,.32,.13],[.62,.48,.33]],
      1:[[.47,.25,.11],[.57,.32,.14],[.40,.22,.12],[.60,.34,.17]],
      2:[[.62,.34,.13],[.52,.28,.12],[.68,.40,.20],[.57,.31,.13]],
      3:[[.65,.48,.29],[.61,.44,.27],[.70,.54,.34],[.57,.47,.34],
         [.58,.47,.33],[.66,.48,.30],[.55,.46,.35],[.72,.58,.39]],
      4:[[.60,.60,.58],[.52,.53,.52],[.67,.67,.63],[.52,.44,.32]],
      5:[[.085,.075,.065],[.66,.40,.17],[.10,.09,.08],[.70,.47,.23],
         [.17,.12,.085],[.09,.085,.08],[.60,.35,.13],[.48,.30,.17]],
      6:[[.86,.85,.80],[.83,.83,.81],[.91,.89,.83],[.79,.78,.73]],
      7:[[.50,.43,.32],[.53,.50,.44],[.40,.37,.31],[.67,.41,.20],
         [.48,.48,.46],[.16,.15,.14],[.57,.44,.29],[.56,.51,.42]]
    }
    base=np.array(palettes[j][rep%len(palettes[j])])
    base=base+rng.uniform(-.02,.02,3)
    z=np.sqrt(np.clip(1-(x/.46)**2-((y+.06)/.53)**2,0,1))
    chestz=np.sqrt(np.clip(1-(x/.56)**2-((y-.8)/.68)**2,0,1))
    shade=np.clip(.60+.36*np.maximum(z,chestz)-.13*x-.04*y+.018*n2,.38,1.1)
'''
assert old in src
src=src.replace(old,new)
src=src.replace("grain=.022*n0+.025*n1+.018*n2",
"""grain=.015*n0+.021*n1+.012*n2
    hair=gaussian_filter(rng.normal(size=(N,N)),(1.4,.4))
    grain+=.022*hair/(hair.std()+1e-8)""")
src=src.replace("fuzz=.013*n0+.014*n1 if longhair else .002*n0",
                "fuzz=.022*n0+.025*n1 if longhair else .003*n0")
src=src.replace("earlen={1:.48,2:.31,5:.44,6:.40}[j]",
                "earlen={1:.56,2:.29,5:.49,6:.40}[j]")
src=src.replace("earx={1:.43,2:.40,5:.42,6:.42}[j]",
                "earx={1:.40,2:.39,5:.43,6:.42}[j]")
src=src.replace("side*earx,.08,.17,earlen","side*earx,.15,.17,earlen")
src=src.replace("line(ex-.06,ey+.06,ex+.06,ey+.07,.012,coat*.65)",
                "line(ex-.06,ey+.06,ex+.06,ey+.075,.018,coat*.55)")
Path("/work/second_renderer.py").write_text(src)
ns={"__name__":"renderer"}
exec(compile(src,"/work/second_renderer.py","exec"),ns)
probes=[]; meta=[]
for pair in range(8):
    for j in range(8):
        for k in range(2):
            rep=2*pair+k
            probes.append(ns["make"](j,0,rep));meta.append((j,0,rep))
a=np.stack(probes).reshape(-1,12288)
np.save("/work/second_probes.npy",a)
np.save("/work/second_metadata.npy",np.array(meta))
for b in range(8): np.save(f"/work/second_{b:02}.npy",a[16*b:16*(b+1)])
print("Candidate maps:\n",np.array(candidates))
print("Second fixed bank",a.shape,a.min(),a.max())
