# WHY: Format and analyze all 64 cat diagnostic probes from passes 13..16, including the monotonic dose-response curves for fluffiness, ruddy warmth, spot contrast, and fur scale.
import numpy as np

p13 = np.load("/work/pass_13.npz")["source__outputs"]
p14 = np.load("/work/pass_14.npz")["source__outputs"]
p15 = np.load("/work/pass_15.npz")["source__outputs"]
p16 = np.load("/work/pass_16.npz")["source__outputs"]

labels13 = [
    "P13.00 Sleek:Ruddy(Aby)", "P13.01 Sleek:Sorrel(Aby)", "P13.02 Sleek:Fawn", "P13.03 Sleek:GoldTan",
    "P13.04 Sleek:SilvGrey", "P13.05 Sleek:CreamWht", "P13.06 Fluf:Brn+Crm(MC)", "P13.07 Fluf:Silv+Wht(MC)",
    "P13.08 Fluf:Ging+Wht(MC)", "P13.09 Fluf:Cream(MC)", "P13.10 Fluf:Smoke(MC)", "P13.11 Fluf:SoftTab(MC)",
    "P13.12 Beng:MedRoset", "P13.13 Beng:DenseSpots", "P13.14 Beng:Marbled", "P13.15 Beng:BuffRoset"
]
labels14 = [
    "P14.00 FB_Aby:Stand(ind)", "P14.01 FB_Aby:Sit(blkt)", "P14.02 FB_Aby:Curl(ind)", "P14.03 FB_Aby:Stand(gr)",
    "P14.04 FB_Ben:Stand(ind)", "P14.05 FB_Ben:Sit(blkt)", "P14.06 FB_Ben:Curl(ind)", "P14.07 FB_Ben:Stand(gr)",
    "P14.08 FB_MC:Stand(ind)", "P14.09 FB_MC:Sit(blkt)", "P14.10 FB_MC:Ging(ind)", "P14.11 FB_MC:Silv(gr)",
    "P14.12 FB_MC:Curl(ind)", "P14.13 Crop:AbyFlank", "P14.14 Crop:BenFlank", "P14.15 Crop:MCFlank"
]
labels15 = [
    "P15.00 Fluff0:SleekBrn", "P15.01 Fluff1:WideFluf", "P15.02 Fluff2:+CrmMane", "P15.03 Fluff3:Varieg",
    "P15.04 Warm0:CoolGrey", "P15.05 Warm1:TaupeFawn", "P15.06 Warm2:RuddyCinn", "P15.07 Warm3:SorrelOrg",
    "P15.08 Spot0:0%(plain)", "P15.09 Spot1:30% spots", "P15.10 Spot2:70% spots", "P15.11 Spot3:100% spots",
    "P15.12 HugeEars:Aby", "P15.13 FlufCheeks:MC", "P15.14 FlufWhiteCat", "P15.15 FlufGreyCat"
]
labels16 = [
    "P16.00 RuddyCat sig=0.0", "P16.01 RuddyCat sig=0.5", "P16.02 RuddyCat sig=1.2", "P16.03 RuddyCat sig=2.5",
    "P16.04 RuddyCat sig=4.5", "P16.05 BrnGryCat sig=0.0", "P16.06 BrnGryCat sig=0.5", "P16.07 BrnGryCat sig=1.2",
    "P16.08 BrnGryCat sig=2.5", "P16.09 BrnGryCat sig=4.5", "P16.10 RudCat:VertStrk", "P16.11 RudCat:HorizStrk",
    "P16.12 RudCat:IsoFine", "P16.13 Pat:BlotchTabby", "P16.14 Pat:Mackerel", "P16.15 Pat:OpenRosette"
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

show_table("PASS 13: CLEAN CAT PORTRAITS (SLEEK vs FLUFFY vs BENGAL)", p13, labels13)
show_table("PASS 14: FULL-BODY CATS & FLANK CROPS", p14, labels14)
show_table("PASS 15: MONOTONIC DOSE-RESPONSE ABLATIONS", p15, labels15)
show_table("PASS 16: FUR-SCALE SWEEP & PATTERN COMPARISON", p16, labels16)

print("\n=== SUMMARY OF CAT-ONLY WINNER (argmax among {u0, u6, u9}) IN PASSES 13..16 ===")
for title, arr, labs in [("P13", p13, labels13), ("P14", p14, labels14), ("P15", p15, labels15), ("P16", p16, labels16)]:
    print(f"\n{title}:")
    for i, lab in enumerate(labs):
        u0, u6, u9 = arr[i, 0], arr[i, 6], arr[i, 9]
        vals = [(u0, "u0(MC?)"), (u6, "u6(Aby?)"), (u9, "u9(Ben?)")]
        vals.sort(reverse=True)
        print(f"  {lab:26s}: u0={u0:+5.2f}  u6={u6:+5.2f}  u9={u9:+5.2f}  -> WINNER: {vals[0][1]} (margin {vals[0][0]-vals[1][0]:+.2f})")
