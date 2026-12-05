"""Build cross-layer comparison tables and figures from runs/layer_XX/results.txt.
Outputs go to results/.

All numbers are transcribed from the three results.txt logs; match counts are
hand counts of the top-10 corpus examples printed in those logs.
"""
import csv, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
os.makedirs(OUT, exist_ok=True)

LAYERS = [2, 6, 10]

# ---------------------------------------------------------------- per-layer metrics
metrics = {
    2:  dict(lam=0.0025, device="cuda", fve=0.867, l0=47.5,
             loss_ep0=0.6532, loss_ep9=0.4068, loss_ep5=0.4149,
             active_ep0=3.49, active_ep9=2.37,
             top1_id=1611, top1_imp=1.4768, top2_imp=0.8911,
             raw447_max=33.18, raw373_min=-33.62, raw659_people_sel=1.25),
    6:  dict(lam=0.005, device="mps (trained) / cuda (re-analysis)", fve=0.771, l0=53.6,
             loss_ep0=None, loss_ep9=None, loss_ep5=None,   # per-epoch log not in results.txt
             active_ep0=3.27, active_ep9=2.62,             # read off training_history.png
             top1_id=255, top1_imp=0.8573, top2_imp=0.7011,
             raw447_max=67.21, raw373_min=-44.02, raw659_people_sel=3.07),
    10: dict(lam=0.009, device="cuda", fve=0.756, l0=64.5,
             loss_ep0=7.7905, loss_ep9=5.7071, loss_ep5=5.8120,
             active_ep0=3.23, active_ep9=3.15,
             top1_id=500, top1_imp=22.9836, top2_imp=0.8109,
             raw447_max=111.62, raw373_min=-90.14, raw659_people_sel=4.51),
}
for L, m in metrics.items():
    m["l0_pct"] = 100 * m["l0"] / 2048
    m["dominance"] = m["top1_imp"] / m["top2_imp"]

with open(f"{OUT}/layer_metrics.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["layer", "lambda", "device", "fve", "active_features_per_token",
                "active_pct", "train_loss_epoch0", "train_loss_epoch5", "train_loss_epoch9",
                "active_pct_epoch0_train", "active_pct_epoch9_train",
                "top_feature_id", "top_feature_mean_act", "second_feature_mean_act",
                "top1_over_top2", "raw447_max_act", "raw373_min_act"])
    for L in LAYERS:
        m = metrics[L]
        w.writerow([L, m["lam"], m["device"], m["fve"], m["l0"], round(m["l0_pct"], 2),
                    m["loss_ep0"], m["loss_ep5"], m["loss_ep9"], m["active_ep0"], m["active_ep9"],
                    m["top1_id"], m["top1_imp"], m["top2_imp"], round(m["dominance"], 2),
                    m["raw447_max"], m["raw373_min"]])

# ---------------------------------------------------------------- category units
# (layer, category, kind, rank, unit, selectivity score, match/10, fires on, type)
# type: entity = fires on the topical token itself; context = fires on function words /
# slots inside a topical passage; lexical = one surface word; confound = off-topic.
units = [
 # layer 2
 (2,"geography","SAE",1,10,13.02,10,"country names (Germany, China, India)","entity"),
 (2,"geography","SAE",2,1628,5.88,10,"the word 'coast'","lexical"),
 (2,"geography","raw",1,288,2.39,5,"mixed (Montenegro, Malta, disembark, electromagnetic)",""),
 (2,"geography","raw",2,57,1.95,2,"mixed (Bosnia, Somalia, methyl, epigen)",""),
 (2,"science","SAE",1,1655,7.27,10,"molecular biology (protein, molecules, receptors)","entity"),
 (2,"science","SAE",2,568,5.34,10,"the word 'water'","lexical"),
 (2,"science","raw",1,271,1.35,1,"mixed (retaliate, excited, Competition)",""),
 (2,"science","raw",2,647,1.27,8,"chemistry/physics fragments (fusion, cad, sulf, spect)",""),
 (2,"people","SAE",1,1888,5.23,10,"the pronoun 'his'","lexical"),
 (2,"people","SAE",2,1409,5.09,10,"famous surnames (Churchill, Caesar, Messi)","entity"),
 (2,"people","raw",1,508,1.38,4,"mixed (Barnes, Murphy, Konami, humanitarian)",""),
 (2,"people","raw",2,659,1.25,7,"first fragment of a name (Krist, Mc, Kap)",""),
 (2,"sports","SAE",1,1636,5.53,9,"game terms (pass, touchdown, strikeouts, goals)","entity"),
 (2,"sports","SAE",2,1407,5.42,0,"number words ('five', 'six')","confound"),
 (2,"sports","raw",1,247,1.24,2,"mostly politics (Party, Republican, Confederate)",""),
 (2,"sports","raw",2,167,1.22,2,"mixed (Grand, cad, tag)",""),
 # layer 6
 (6,"geography","SAE",1,757,18.69,10,"country names (Germany, China, Japan)","entity"),
 (6,"geography","SAE",2,93,11.10,10,"seas and large regions (Pacific, Gulf, Sinai)","entity"),
 (6,"geography","raw",1,67,2.66,6,"countries mixed with the C in degrees C",""),
 (6,"geography","raw",2,288,2.43,7,"places mixed with humanitarian, Hindu",""),
 (6,"science","SAE",1,1320,10.71,10,"chemicals (chlorine, cadmium, sulfide)","entity"),
 (6,"science","SAE",2,1104,9.33,10,"molecular biology (transcription, receptors, neurons)","entity"),
 (6,"science","raw",1,738,2.19,4,"mixed (az, magazines, condom, mezz)",""),
 (6,"science","raw",2,517,2.14,2,"mixed (velocity, Cadmium, county, father)",""),
 (6,"people","SAE",1,29,8.62,10,"famous surnames (Churchill, Spears, Federer)","entity"),
 (6,"people","SAE",2,1467,7.90,10,"first fragment of a surname (Fin, Ald, McN)","entity"),
 (6,"people","raw",1,659,3.07,9,"first letter of a surname (L, K, Mac)",""),
 (6,"people","raw",2,641,1.83,0,"mixed word fragments",""),
 (6,"sports","SAE",1,381,10.28,10,"goals and scoring (goal, scored, touchdown)","entity"),
 (6,"sports","SAE",2,1109,8.60,10,"football clubs and stadiums (Football, NFL)","entity"),
 (6,"sports","raw",1,500,2.10,5,"mixed (Aberdeen, goals, coup, majority)",""),
 (6,"sports","raw",2,651,1.92,3,"mixed (season, nest, book)",""),
 # layer 10
 (10,"geography","SAE",1,1496,21.28,10,"'of'/'in' right after a place noun (coast of, part of)","context"),
 (10,"geography","SAE",2,396,18.37,10,"country names (Ireland, Romania, India)","entity"),
 (10,"geography","raw",1,436,3.65,0,"articles and generic nouns (a, week, day)",""),
 (10,"geography","raw",2,238,3.52,0,"numbers in sports and measurements",""),
 (10,"science","SAE",1,1274,18.88,10,"function words inside a biology passage","context"),
 (10,"science","SAE",2,531,18.83,10,"punctuation and pieces of chemical names","context"),
 (10,"science","raw",1,678,7.32,5,"tokens in physical-property descriptions",""),
 (10,"science","raw",2,255,5.42,1,"abstract nouns (comprehension, discipline)",""),
 (10,"people","SAE",1,1516,16.10,10,"last fragment of a rare surname (Scarn-ati, Gond-ry)","entity"),
 (10,"people","SAE",2,750,14.94,10,"famous surnames (Baldwin, Churchill, Federer)","entity"),
 (10,"people","raw",1,659,4.51,10,"first letter of a surname (C, L, K)",""),
 (10,"people","raw",2,680,4.43,0,"mixed (Acts, December, was)",""),
 (10,"sports","SAE",1,1843,14.35,10,"'the' right before a team name","context"),
 (10,"sports","SAE",2,1320,14.03,10,"names of sports (football, rugby, cricket)","entity"),
 (10,"sports","raw",1,460,4.61,4,"mixed (remaining, Draft, torpedo)",""),
 (10,"sports","raw",2,533,3.76,4,"mixed (off, won, from)",""),
]
with open(f"{OUT}/category_units.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["layer", "category", "unit_kind", "rank", "unit_id", "selectivity",
                "top10_match", "fires_on", "sae_feature_type"])
    w.writerows(units)

def mean_match(L, kind, ranks=(1, 2)):
    v = [u[6] for u in units if u[0] == L and u[2] == kind and u[3] in ranks]
    return sum(v) / len(v)

def selectivity_ratio(L):
    r = []
    for c in ["geography", "science", "people", "sports"]:
        s = [u[5] for u in units if u[0] == L and u[1] == c and u[2] == "SAE" and u[3] == 1][0]
        n = [u[5] for u in units if u[0] == L and u[1] == c and u[2] == "raw" and u[3] == 1][0]
        r.append(s / n)
    return r

summary = {}
for L in LAYERS:
    types = [u[8] for u in units if u[0] == L and u[2] == "SAE"]
    summary[L] = dict(
        sae_match=mean_match(L, "SAE"), raw_match=mean_match(L, "raw"),
        sae_match_top1=mean_match(L, "SAE", (1,)), raw_match_top1=mean_match(L, "raw", (1,)),
        ratios=selectivity_ratio(L),
        **{t: types.count(t) for t in ["entity", "context", "lexical", "confound"]})
    s = summary[L]
    print(L, {k: (round(v, 2) if isinstance(v, float) else v) for k, v in s.items() if k != "ratios"},
          "ratios", [round(x, 2) for x in s["ratios"]], "mean", round(sum(s["ratios"]) / 4, 2))
for L in LAYERS:
    print(L, "dominance", round(metrics[L]["dominance"], 2), "L0%", round(metrics[L]["l0_pct"], 2))

with open(f"{OUT}/category_summary.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["layer", "sae_mean_match_top2", "raw_mean_match_top2", "sae_mean_match_top1",
                "raw_mean_match_top1", "selectivity_ratio_geo", "selectivity_ratio_sci",
                "selectivity_ratio_people", "selectivity_ratio_sports", "selectivity_ratio_mean",
                "sae_entity", "sae_context", "sae_lexical", "sae_confound"])
    for L in LAYERS:
        s = summary[L]
        w.writerow([L, s["sae_match"], s["raw_match"], s["sae_match_top1"], s["raw_match_top1"],
                    *[round(x, 2) for x in s["ratios"]], round(sum(s["ratios"]) / 4, 2),
                    s["entity"], s["context"], s["lexical"], s["confound"]])

# ---------------------------------------------------------------- figures
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": TEXT,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlesize": 11,
                     "axes.titleweight": "bold", "axes.spines.top": False,
                     "axes.spines.right": False})
xl = [f"Layer {L}" for L in LAYERS]

def style(ax):
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)

def bar_labels(ax, bars, fmt):
    for b in bars:
        ax.annotate(fmt(b.get_height()), (b.get_x() + b.get_width() / 2, b.get_height()),
                    xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
                    fontsize=9, color=TEXT)

# Figure 1: reconstruction / sparsity / dominance / outlier neurons
fig, axes = plt.subplots(1, 4, figsize=(13, 3.4))
ax = axes[0]
b = ax.bar(xl, [metrics[L]["fve"] for L in LAYERS], color=BLUE, width=0.55)
bar_labels(ax, b, lambda v: f"{v:.3f}")
ax.set_ylim(0, 1); ax.set_title("Variance explained"); ax.set_ylabel("FVE")
ax = axes[1]
b = ax.bar(xl, [metrics[L]["l0"] for L in LAYERS], color=BLUE, width=0.55)
bar_labels(ax, b, lambda v: f"{v:.1f}")
ax.set_ylim(0, 80); ax.set_title("Active features per token"); ax.set_ylabel("of 2,048")
ax = axes[2]
b = ax.bar(xl, [metrics[L]["dominance"] for L in LAYERS], color=BLUE, width=0.55)
bar_labels(ax, b, lambda v: f"{v:.1f}x")
ax.set_ylim(0, 33); ax.set_title("Top feature vs. runner-up"); ax.set_ylabel("mean activation ratio")
ax = axes[3]
ax.plot(LAYERS, [metrics[L]["raw447_max"] for L in LAYERS], color=BLUE, lw=2, marker="o", ms=7)
ax.plot(LAYERS, [abs(metrics[L]["raw373_min"]) for L in LAYERS], color=ORANGE, lw=2, marker="o", ms=7)
ax.annotate("neuron 447 (max)", (10, 111.6), xytext=(-6, 6), textcoords="offset points",
            ha="right", fontsize=9, color=TEXT)
ax.annotate("neuron 373 (|min|)", (6, 44.0), xytext=(4, -16), textcoords="offset points",
            ha="left", fontsize=9, color=TEXT)
ax.set_xticks(LAYERS, xl); ax.set_ylim(0, 125)
ax.set_title("Outlier raw neurons"); ax.set_ylabel("peak |activation|")
for a in axes: style(a)
fig.tight_layout()
fig.savefig(f"{OUT}/fig_layer_metrics.png", dpi=200, bbox_inches="tight")
plt.close(fig)

# Figure 2: category features - match counts and feature types
fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6), gridspec_kw={"width_ratios": [1, 1]})
ax = axes[0]
x = np.arange(3); w = 0.36
b1 = ax.bar(x - w / 2 - 0.01, [summary[L]["sae_match"] for L in LAYERS], w, color=BLUE, label="SAE features")
b2 = ax.bar(x + w / 2 + 0.01, [summary[L]["raw_match"] for L in LAYERS], w, color=ORANGE, label="Raw neurons")
bar_labels(ax, b1, lambda v: f"{v:.1f}"); bar_labels(ax, b2, lambda v: f"{v:.1f}")
ax.set_xticks(x, xl); ax.set_ylim(0, 11.5); ax.set_ylabel("top-10 examples on topic (of 10)")
ax.set_title("On-topic examples, top-2 units per category")
ax.legend(frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.1))
style(ax)
ax = axes[1]
order = [("entity", "Fires on the topic token", BLUE), ("context", "Fires on context / slot", ORANGE),
         ("lexical", "Single surface word", AQUA), ("confound", "Off-topic", YELLOW)]
bottom = np.zeros(3)
for key, lab, col in order:
    vals = np.array([summary[L][key] for L in LAYERS], dtype=float)
    ax.bar(x, vals, 0.55, bottom=bottom, color=col, label=lab, edgecolor="white", linewidth=2)
    for i, v in enumerate(vals):
        if v:
            ax.text(x[i], bottom[i] + v / 2, f"{int(v)}", ha="center", va="center", fontsize=9,
                    color="white" if key == "entity" else TEXT)
    bottom += vals
ax.set_xticks(x, xl); ax.set_ylim(0, 8.5); ax.set_ylabel("SAE features (of 8)")
ax.set_title("What the category features fire on")
ax.legend(frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.1), fontsize=9)
style(ax)
fig.tight_layout()
fig.savefig(f"{OUT}/fig_layer_categories.png", dpi=200, bbox_inches="tight")
plt.close(fig)
print("done")
