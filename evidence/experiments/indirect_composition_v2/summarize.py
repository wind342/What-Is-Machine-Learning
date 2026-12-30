"""Plot the paired criterion and tabulate both directional accuracies and functional probes."""
from pathlib import Path
import csv
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

OUT=Path(__file__).resolve().parents[2]/"output"/Path(__file__).resolve().parent.name
NAMES=("transformer","position","mlp","reach")
LABELS=("Dynamic attention","Position only","MLP","Reach2")
COLORS=("#006096","#b94b16","#087c63","#66459C")
LEVELS=(0,1,4,16,64)
TICKS=("0%","1.5625%","6.25%","25%","100%")


def read(name):
    with (OUT/name).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def plot(rows):
    fig=plt.figure(figsize=(14,7.1),facecolor="#fbfaf7")
    fig.text(.06,.91,"Can data compensate for content-dependent attention?",
             fontsize=22,fontweight="bold",color="#142838")
    fig.text(.06,.855,"Two permutations, eight symbols   /   114,688 training inputs   /   8,960 unseen questions   /   48 epochs",
             fontsize=12,color="#455769")
    ax=fig.add_axes([.09,.225,.39,.47],facecolor="#fbfaf7")
    fig.text(.06,.756,"A    Both orders correct on the same question",fontsize=13,fontweight="bold")
    fig.text(.55,.756,"B    Accuracy by trained order",fontsize=13,fontweight="bold")
    ax.yaxis.set_major_formatter(PercentFormatter(100))
    ax.set_yticks(np.arange(0,101,20))
    ax.grid(axis="y",color="#d7dcde")
    ax.set_axisbelow(True)
    ax.set_xticks(range(5),TICKS)
    ax.set_ylim(-4,105)
    ax.set_xlim(-.13,4.13)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=7,colors="#384d5d")
    for i,n in enumerate(NAMES):
        vals=[float(rows[n,k]["paired"])*100 for k in LEVELS]
        ax.plot(range(5),vals,color=COLORS[i],lw=2.4,marker=("o","s","^","D")[i],
                ms=9-i,markeredgewidth=.75,markeredgecolor="white",
                label=LABELS[i],linestyle=("-","--","-.",":")[i])
    ax.legend(loc="upper center",bbox_to_anchor=(.5,-.135),ncol=2,frameon=False,fontsize=10.5)
    bx=fig.add_axes([.55,.184,.41,.524])
    bx.axis("off")
    bx.set_xlim(0,10)
    bx.set_ylim(-.55,9)
    for j in range(4):
        bx.text(4.37+1.56*j,8.65,TICKS[j+1],ha="center",fontsize=10,color="#40586a")
    for i,n in enumerate(NAMES):
        for t,field in enumerate(("forward","reverse")):
            y=7.78-i*2.13-t*.91
            if not t:
                bx.text(.02,y-.455,LABELS[i],va="center",fontsize=10,
                        fontweight="bold",color=COLORS[i])
            bx.text(3.25,y,"F" if not t else "R",ha="center",va="center",fontsize=10)
            for j,k in enumerate(LEVELS[1:]):
                val=float(rows[n,k][field])
                x=4.37+1.56*j
                bx.add_patch(plt.Rectangle((x-.756,y-.432),1.512,.864,
                                           color=COLORS[i],alpha=.05+val*.9,lw=0))
                bx.text(x,y,f"{val:.2%}",ha="center",va="center",fontsize=10,
                        color="white" if val>.65 else "#0e2336")
    fig.text(.06,.068,"The five settings vary the fraction of training rows for which F = g(f(q)) and R = f(g(q)) differ. Spacing is categorical.",
             fontsize=10,color="#3a5263")
    fig.text(.06,.034,"At 0% both label sets coincide, so the shared predictor cannot give both distinct answers. One initialization per setting.",
             fontsize=10,color="#3a5263")
    fig.savefig(OUT/"constraint_sweep.png",dpi=155)
    plt.close(fig)


def pct(v):
    return f"{float(v):.2%}" if v!="" else "—"


def report():
    rows={(r["model"],int(r["level"])):r for r in read("paired.csv")}
    cells={(r["model"],int(r["level"]),r["mode"]):r for r in read("fit.csv")}
    curves=read("trajectories.csv")
    verified=json.loads((OUT/"verified.json").read_text())
    assert len(rows)==20 and len(cells)==36 and len(curves)==180
    plot(rows)
    lines=["# Training constraints and attention in two-table composition","",
           "We train one predictor on F = g(f(q)) and a second on R = f(g(q)). Both see the same "
           "17 symbols. No order flag, intermediate result or target is available at inference. "
           "Every conflict question has two distinct correct answers under the two rules.","",
           "![Accuracy by constraint fraction](constraint_sweep.png)","",
           "## Same question, both answers correct","",
           "For each unseen conflict question give credit only if the F-trained predictor returns F "
           "and the R-trained predictor returns R. This paired rate penalizes a fixed order preference. "
           "At 0% the two label sets are identical and the same trained model serves both roles. "
           "Its paired score is zero by construction. No order can be inferred from those labels.","",
           "| Distinguishing fraction | Rows | Dynamic | Position only | MLP | Reach2 | Dynamic − position (pp) |",
           "|---|---:|---:|---:|---:|---:|---:|"]
    for d,title in zip(LEVELS,TICKS):
        values=[float(rows[n,d]["paired"]) for n in NAMES]
        lines.append(f'| {title} | {d*1792:,} | '+" | ".join(map(pct,values))+
                     f' | {100*(values[0]-values[1]):+.2f} |')
    lines+=["","## Directional scores on unseen tables","",
            "F and R at 0% give the two choices of the shared model. For other rows they refer to "
            "the corresponding separately trained weights. Agreement accuracy is averaged over "
            "the two versions on a second held set of 8,960 questions where both orders coincide.",
            "","| Model | Fraction | F correct | R correct | Both correct / 8,960 | Agreement accuracy |",
            "|---|---|---:|---:|---:|---:|"]
    for n,label in zip(NAMES,LABELS):
        for d,title in zip(LEVELS,TICKS):
            v=rows[n,d]
            lines.append(f'| {label} | {title} | {pct(v["forward"])} | {pct(v["reverse"])} | '
                         f'{int(v["both"]):,} | {pct(v["agree"])} |')
    lines+=["","## Training fit and transfer over time","",
            "The first two percentages refer to the distinguishing and ambiguous training subsets at epoch "
            "48. Later columns refer to all unseen conflict questions, scored under the trained order.",
            "","| Model | Fraction | Order | Fit distinguishing | Fit ambiguous | Epoch 4 | 16 | 32 | 48 |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|"]
    for n,label in zip(NAMES,LABELS):
        for d,title in zip(LEVELS[1:],TICKS[1:]):
            for order in ("forward","reverse"):
                v=cells[n,d,order]
                scores=[pct(int(r[order])/8960) for r in curves if r["model"]==n and
                        int(r["level"])==d and r["mode"]==order and int(r["epoch"])>0]
                assert len(scores)==4
                lines.append(f'| {label} | {title} | {order} | {pct(v["fit_marked"])} | '
                             f'{pct(v["fit_unmarked"])} | '+" | ".join(scores)+" |")
    lines+=["","## Paper 19 response on fixed questions","",
            "The measurement uses the same counterfactual training panel in every cell. At frozen weights, "
            "h is the gradient of the mean held F-minus-R logit. Gradients b and c are from cross-entropy "
            "on 7,168 training-bank conflict rows labeled F and R. Only 1,792 of these occur in the lowest "
            "nonzero mixture and none at 0%. The rates −h·b and −h·c are virtual first-order rates at Q = I. "
            "For the same panel, c−b equals the gradient of its mean logit margin. Cosine measures alignment "
            "of h with c−b. It does not measure accuracy or predict the full Adam trajectory. A positive "
            "contrast can occur even if both rates have the same sign.","",
            "| Model | Fraction | Order | Initial cosine | Epoch 4 | Epoch 48 | F rate at 48 | R rate at 48 |",
            "|---|---|---|---:|---:|---:|---:|---:|"]
    for n,label in zip(NAMES,LABELS):
        for d,title in zip(LEVELS,TICKS):
            for order in (("forward","reverse") if d else ("agree",)):
                a=[r for r in curves if r["model"]==n and int(r["level"])==d and r["mode"]==order]
                cos=" | ".join(f'{float(r["alignment"]):.4f}' for r in [a[0],a[1],a[-1]])
                lines.append(f'| {label} | {title} | {order} | {cos} | '
                             f'{float(a[-1]["d_forward"]):.5g} | {float(a[-1]["d_reverse"]):.5g} |')
    lines+=["","## Checks and scope","",
            f'The two split banks used {verified["table_banks"][0]:,} and {verified["table_banks"][1]:,} '
            "permutations with zero overlap in either role. All 36 saved checkpoints reproduced the training "
            "counts and every held prediction. Nine are the original 48-epoch endpoints. The longer Reach2 "
            "continuation is excluded. The same seed, shuffle, learning-rate schedule and update count apply "
            "to every cell. One run per condition does not estimate seed variability.","",
            "[Protocol](../../experiments/indirect_composition_v2/README.md) · [Paired scores](paired.csv) · "
            "[Training fit](fit.csv) · [All checkpoints](trajectories.csv)"]
    (OUT/"REPORT.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    print("\n".join(lines[12:19]))

if __name__=="__main__":
    report()
