# WHY: Format and analyze all 64 stimulus responses from passes 9..12, including controlled factorial contrasts for {u0, u6, u9, u10} and pairwise confirmation contrasts for all other units.
import numpy as np

p9  = np.load("/work/pass_9.npz")["source__outputs"]
p10 = np.load("/work/pass_10.npz")["source__outputs"]
p11 = np.load("/work/pass_11.npz")["source__outputs"]
p12 = np.load("/work/pass_12.npz")["source__outputs"]

labels9 = [
    "P9.00 FineNoise:SilvGrey", "P9.01 FineNoise:BrnGrey", "P9.02 FineNoise:Ruddy", "P9.03 FineNoise:Charcoal",
    "P9.04 Orient:HorizStrk", "P9.05 Orient:VertStrk", "P9.06 Orient:Diag45", "P9.07 Orient:IsoMed0.8",
    "P9.08 GoldSpots r=1.0", "P9.09 GoldSpots r=2.0", "P9.10 GoldSpots r=3.0", "P9.11 GoldSpots r=5.0",
    "P9.12 SilvSpots r=2.0", "P9.13 SilvSpots r=3.5", "P9.14 Mackerel:GoldTan", "P9.15 Mackerel:SilvGrey"
]
labels10 = [
    "P10.00 FB:MinPinBT(ind)", "P10.01 FB:MinPinBT(neut)", "P10.02 Sit:MinPinBT(nt)", "P10.03 MinPinBT_NoBrows",
    "P10.04 MinPinBT_+Brows", "P10.05 Sit:MinPinRed(nt)", "P10.06 FB:MinPinRed(nt)", "P10.07 Port:MinPinRed",
    "P10.08 2x2:Smooth+Dog", "P10.09 2x2:Ticked+Cat", "P10.10 2x2:Smooth+Cat", "P10.11 2x2:Ticked+Dog",
    "P10.12 BengalSpot(neut)", "P10.13 BengalMarb(neut)", "P10.14 Crop:MinPinBT", "P10.15 Crop:BengalRoset"
]
labels11 = [
    "P11.00 MC:BrnTabby", "P11.01 MC:SilvTabby", "P11.02 MC:BlackSmoke", "P11.03 MC:BicolorTabby",
    "P11.04 MC:TortieCalico", "P11.05 MC:GingerTabby", "P11.06 CloseCat:Grey", "P11.07 CloseCat:Aby",
    "P11.08 CloseCat:Bengal", "P11.09 CloseCat:MC_Brn", "P11.10 Abl:CatEyesWhsk", "P11.11 Abl:DogEyesNose",
    "P11.12 Blknt:Abyssinian", "P11.13 Blknt:Bengal", "P11.14 Blknt:MaineCoon", "P11.15 Blknt:MinPinBT"
]
labels12 = [
    "P12.00 Sam(snow_sky,sm)", "P12.01 GP(gr_fnc,badgr)", "P12.02 Sam(snow_sky,pt)", "P12.03 GP(gr_fnc,flp)",
    "P12.04 Newf(gr,flp,blz)", "P12.05 ScotT*(gr,beard)", "P12.06 Newf(water,FB)", "P12.07 ScotT*(gr,FB)",
    "P12.08 Shiba(neut,uraj)", "P12.09 Pom*(neut,fluf)", "P12.10 Shiba_FB(neut)", "P12.11 Pom*_FB(neut)",
    "P12.12 Pug:Fawn(indr)", "P12.13 Pug:Apric(grass)", "P12.14 WhT*:Port(gr)", "P12.15 WhT*:FB(gr)"
]

anchor = {7: "Pom", 8: "WhT", 11: "Sco"}
hdr = "Stimulus                  " + "".join(f"  u{u:2d}{'*' if u in anchor else ' '}" for u in range(12)) + " | Top 3"

def show_table(title, arr, labels):
    print(f"\n=== {title} ===")
    print(hdr)
    for i, lab in enumerate(labels):
        row = arr[i]
        top3 = np.argsort(-row)[:3]
        tstr = " ".join(f"u{u}({row[u]:+.1f})" for u in top3)
        print(f"{lab:26s}" + "".join(f"{v:+6.1f}" for v in row) + f" | {tstr}")

show_table("PASS 9: TEXTURE, ORIENTATION, COLOR, SPOT-RADIUS, STRIPES", p9, labels9)
show_table("PASS 10: MIN PIN vs CATS (2x2 FACTORIAL & COAT CROPS)", p10, labels10)
show_table("PASS 11: MAINE COON MORPHS, CAT-FACE ABLATION, BLANKET 4-WAY", p11, labels11)
show_table("PASS 12: CONFIRMATION CONTRASTS (GP/SAM, NEWF/SCOT, SHIBA/POM, PUG/WHT)", p12, labels12)

print("\n=== KEY CONTROLLED CONTRASTS (PASSES 9..12) ===")
# 1. 2x2 Factorial on identical Ruddy color (P10.08..P10.11):
print("2x2 Ruddy {Dog, Cat} x {Smooth, Ticked} for {u0, u6, u9, u10, u1, u7}:")
for u in [0, 6, 9, 10, 1, 7]:
    sd, tc, sc, td = p10[8,u], p10[9,u], p10[10,u], p10[11,u]
    cat_eff = 0.5*((sc - sd) + (tc - td))
    tick_eff = 0.5*((td - sd) + (tc - sc))
    print(f"  u{u:2d}: Sm+Dog={sd:+5.1f}  Sm+Cat={sc:+5.1f}  Tk+Dog={td:+5.1f}  Tk+Cat={tc:+5.1f} | CatEffect={cat_eff:+5.2f}, TickEffect={tick_eff:+5.2f}")

# 2. Cat vs Dog eyes/nose/whiskers on identical brown-grey head (P11.10 - P11.11)
print("\nCat-vs-Dog face swap on identical brown-grey head (P11.10 - P11.11):")
for u in [0, 6, 9, 10, 1, 5, 7]:
    print(f"  u{u:2d}: Cat={p11[10,u]:+5.1f}, Dog={p11[11,u]:+5.1f}, delta={p11[10,u]-p11[11,u]:+5.2f}")

# 3. MinPin eyebrow dots ablation (P10.04 - P10.03)
print("\nMinPin B&T eyebrow dots ablation (P10.04 - P10.03):")
for u in [0, 6, 9, 10, 1, 4, 5]:
    print(f"  u{u:2d}: NoBrows={p10[3,u]:+5.1f}, +Brows={p10[4,u]:+5.1f}, delta={p10[4,u]-p10[3,u]:+5.2f}")

# 4. Great Pyrenees vs Samoyed (P12.00..P12.03)
print("\nGreat Pyrenees vs Samoyed (u2 vs u3):")
for idx in range(4):
    print(f"  {labels12[idx]:25s}: u2={p12[idx,2]:+5.2f}, u3={p12[idx,3]:+5.2f}, (u2-u3)={p12[idx,2]-p12[idx,3]:+5.2f}")

# 5. Shiba Inu vs Pomeranian (P12.08..P12.11)
print("\nShiba Inu vs Pomeranian (u1 vs u7*):")
for idx in range(8, 12):
    print(f"  {labels12[idx]:25s}: u1={p12[idx,1]:+5.2f}, u7*={p12[idx,7]:+5.2f}, (u1-u7)={p12[idx,1]-p12[idx,7]:+5.2f}")
