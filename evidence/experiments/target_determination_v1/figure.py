"""Display pair zero in sampling order. Every stripe is one model initialization."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import ListedColormap
from prepare import OUT, net


def main():
    mask, labels, forced = np.load(OUT / "pairs.npy")[0].T
    with np.load(OUT / "fits.npz") as data:
        p = data["predictions"][0]
        assert (data["errors"][0] == 0).all()
    n = len(p)
    focus = np.flatnonzero(forced[0] & net.BITS)
    free = np.flatnonzero(((mask[0] | forced[0]) & net.BITS) == 0)
    fig = plt.figure(figsize=(12.2, 6.7), facecolor="#fbfaf6")
    ink, teal, orange = "#152f45", "#23618a", "#db762a"
    def text(x, y, s, size=10, color=ink, bold=False, **kw):
        fig.text(x, y, s, va="center", fontsize=size, color=color,
                 weight="bold" if bold else "normal", **kw)
    text(.055,.927,"Same number of functions, different answers fixed in advance",20,bold=True)
    text(.055,.861,"6 training examples per arm    /    20 compatible functions    /    128 paired starts    /    first pair",11)
    text(.055,.78,"Query",11,bold=True)
    text(.147,.78,"Votes for 1",11,bold=True)
    text(.31,.78,"Predictions across 128 starts",11,bold=True)
    text(.831,.78,"Trained 1s",11,bold=True)
    def stripe(q, a, y):
        fixed = bool(forced[a] & (1<<q))
        candidates, _ = bank
        votes = ((candidates[(candidates & mask[a])==labels[a]] >> int(q)) & 1).sum()
        outcomes = (p[:,a] >> int(q)) & 1
        text(.055,y,format(q,"04b"),10,bold=fixed,family="monospace")
        text(.15,y,f"{votes:2d} / 20",10,family="monospace")
        ax = fig.add_axes([.31,y-.013,.49,.026])
        ax.imshow(outcomes[None,:],cmap=ListedColormap([teal,orange]),vmin=0,vmax=1,
                  aspect="auto", interpolation="nearest")
        ax.axis("off")
        text(.835,y,f"{outcomes.sum():3d} / {n}",10,family="monospace")
    from prepare import census
    bank = census()
    text(.055,.718,"A     Four held questions with unanimous answers",11,teal,True)
    for i,q in enumerate(focus):
        stripe(q,0,.669-i*.039)
    text(.055,.493,"B     The same questions after replacing two training examples",11,teal,True)
    for i,q in enumerate(focus):
        stripe(q,1,.444-i*.039)
    text(.055,.268,"C     The other six held questions from A",11,teal,True)
    for i,q in enumerate(free):
        stripe(q,0,.222-i*.032)
    for x,c,k in [(.798,teal,0),(.887,orange,1)]:
        text(x,.861,"■",13,c)
        text(x+.021,.861,str(k),10,ink,True)
    fig.savefig(OUT / "comparison.png",dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    main()
