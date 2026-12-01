# WHY: Format and analyze all 64 stimulus responses from passes 5..8 alongside cumulative per-unit top stimuli across passes 1..8.
import numpy as np

p1 = np.load("/work/pass_1.npz")["source__outputs"]
p2 = np.load("/work/pass_2.npz")["source__outputs"]
p3 = np.load("/work/pass_3.npz")["source__outputs"]
p4 = np.load("/work/pass_4.npz")["source__outputs"]
p5 = np.load("/work/pass_5.npz")["source__outputs"]
p6 = np.load("/work/pass_6.npz")["source__outputs"]
p7 = np.load("/work/pass_7.npz")["source__outputs"]
p8 = np.load("/work/pass_8.npz")["source__outputs"]

labels5 = [
    "P5.00 Samoyed(snow,pnt)", "P5.01 Samoyed(grass,pnt)", "P5.02 GreatPyr(grass,flp)", "P5.03 GP_Badger(grass)",
    "P5.04 FullBody:Samoyed", "P5.05 FullBody:GreatPyr", "P5.06 GP_Badger(snow)", "P5.07 Samoyed+FLOPPY",
    "P5.08 PugAbl:FawnOnly", "P5.09 PugAbl:+BlkMask", "P5.10 PugFull(grass)", "P5.11 PugSilver(indr)",
    "P5.12 FullBody:Pug", "P5.13 FullBody:Wheaten*", "P5.14 Port:Wheaten(indr)*", "P5.15 BlackPug(indr)"
]
labels6 = [
    "P6.00 Port:Newf(grass)", "P6.01 FullBody:Newf(gr)", "P6.02 Port:Newf(water)", "P6.03 LandseerNewf(gr)",
    "P6.04 FullBody:ScotT*(gr)", "P6.05 Silh:ScotT*(light)", "P6.06 FB:MinPinBT(indr)", "P6.07 FB:MinPinBT(grass)",
    "P6.08 Port:MinPinBT(indr)", "P6.09 Port:MinPinBT(gr)", "P6.10 FB:MinPinRed(indr)", "P6.11 FB:MinPinRed(gr)",
    "P6.12 Port:MinPinChocTan", "P6.13 Split:BlkTop+TanBt", "P6.14 GlossyMahogRed", "P6.15 HeavyShaggyBlack"
]
labels7 = [
    "P7.00 Port:AbyRuddy(ind)", "P7.01 Port:AbySorrel(in)", "P7.02 FB:Abyssinian(ind)", "P7.03 Port:Aby(grass)",
    "P7.04 Port:Bengal(indr)", "P7.05 FB:Bengal(indr)", "P7.06 FB:Bengal(grass)", "P7.07 FB:SilverBengal",
    "P7.08 Port:MC_BrnTabby", "P7.09 Port:MC_SilvTabby", "P7.10 Port:MC_OrgTabby", "P7.11 FB:MaineCoon",
    "P7.12 FineTickedRuddy", "P7.13 RosettesOnSilver", "P7.14 ShaggyGreyBrnFur", "P7.15 NeutralGreyCatFace"
]
labels8 = [
    "P8.00 Port:ShibaRed(ind)", "P8.01 FB:ShibaRed(grass)", "P8.02 Port:ShibaCream", "P8.03 Port:ShibaBlkTan",
    "P8.04 Port:Pom*(indoor)", "P8.05 FB:Pom*(grass)", "P8.06 Port:PomCream*", "P8.07 OrgTop+WhtBot(gr)",
    "P8.08 SolidOrgOval(gr)", "P8.09 GreyFreq sig=0.3", "P8.10 GreyFreq sig=1.0", "P8.11 GreyFreq sig=2.5",
    "P8.12 GreyFreq sig=6.0", "P8.13 GoldSpots r=1.4", "P8.14 GoldSpots r=3.2", "P8.15 GoldSpots r=8.5"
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

show_table("PASS 5: WHITE DOGS, PUG ABLATIONS, WHEATEN", p5, labels5)
show_table("PASS 6: DARK DOGS (NEWF, SCOT, MIN PIN)", p6, labels6)
show_table("PASS 7: CATS (ABYSSINIAN, BENGAL, MAINE COON)", p7, labels7)
show_table("PASS 8: SHIBA, POM, FREQ & SPOT-SCALE SWEEPS", p8, labels8)

# Pairwise differences for key contrasts!
print("\n=== KEY CONTROLLED CONTRASTS ===")
print(f"Pug mask ablation (P5.09 - P5.08):        u5 delta = {p5[9,5]-p5[8,5]:+.2f} (from {p5[8,5]:+.2f} to {p5[9,5]:+.2f})")
print(f"Urajiro white bottom (P8.07 - P8.08):     u1 delta = {p8[7,1]-p8[8,1]:+.2f}, u7[Pom] delta = {p8[7,7]-p8[8,7]:+.2f}, u6 delta = {p8[7,6]-p8[8,6]:+.2f}, u0 delta = {p8[7,0]-p8[8,0]:+.2f}")
print(f"White Floppy vs Pointed (P4.14 - P4.13):  u2 delta = {p4[14,2]-p4[13,2]:+.2f}, u3 delta = {p4[14,3]-p4[13,3]:+.2f}, (u2-u3) shift = {(p4[14,2]-p4[14,3])-(p4[13,2]-p4[13,3]):+.2f}")
print(f"Snow Floppy vs Pointed (P5.07 - P5.00):   u2 delta = {p5[7,2]-p5[0,2]:+.2f}, u3 delta = {p5[7,3]-p5[0,3]:+.2f}, (u2-u3) shift = {(p5[7,2]-p5[7,3])-(p5[0,2]-p5[0,3]):+.2f}")

# Top 6 stimuli for u0, u1, u6, u9, u10 across passes 5..8
all58 = np.vstack([p5, p6, p7, p8])
lab58 = labels5 + labels6 + labels7 + labels8
rel58 = all58 - all58.mean(axis=1, keepdims=True)
print("\n=== TOP 8 STIMULI (PASSES 5..8) FOR EVERY UNNAMED UNIT (by raw logit) ===")
for u in [0, 1, 2, 3, 4, 5, 6, 9, 10]:
    order = np.argsort(-all58[:, u])[:8]
    print(f"u{u:2d}: " + ", ".join(f"{lab58[i]}({all58[i,u]:+.1f})" for i in order))
