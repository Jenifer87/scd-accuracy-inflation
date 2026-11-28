# ------------------------------------------------------------------ new figures for the revision


def n_ci():
    """Inflation with 95% intervals: hand-crafted (source bootstrap with
    retraining) and fine-tuned networks (five paired seeds)."""
    R = [("Tushabe", "grey · forest", .027, .013, .090, .010),
         ("Tushabe", "grey · logistic", .043, .004, .121, .020),
         ("Tushabe", "colour · forest", .034, -.011, .094, .079),
         ("Tushabe", "colour · logistic", .090, .056, .156, .010),
         ("Tushabe", "ResNet-18, fine-tuned", .019, .008, .031, .005),
         ("Tushabe", "EfficientNet-B0, fine-tuned", .011, .006, .015, .001),
         ("RedTell", "grey · forest", .101, -.027, .382, .055),
         ("RedTell", "grey · logistic", .090, -.057, .290, .139),
         ("RedTell", "colour · forest", .085, -.037, .415, .059),
         ("RedTell", "colour · logistic", .029, -.125, .367, .158),
         ("RedTell", "ResNet-18, fine-tuned", -.012, -.054, .029, .774),
         ("RedTell", "EfficientNet-B0, fine-tuned", .002, -.037, .041, .446)]
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    ypos, yl, bold = [], [], []
    y = 0
    for corpus in ("Tushabe", "RedTell"):
        y += 1
        ypos.append(-y); yl.append(corpus + ("  (re-photographed fields)" if corpus == "Tushabe"
                                             else "  (byte-identical duplicates, 61 images)"))
        bold.append(True)
        for r in [r for r in R if r[0] == corpus]:
            y += 1
            net = "fine-tuned" in r[1]
            c = BLUE if net else (RED if r[5] < 0.05 else GREY)
            ax.plot([r[3], r[4]], [-y, -y], color=c, lw=2.2, solid_capstyle="round")
            ax.plot(r[2], -y, "D" if net else "o", color=c, ms=6)
            ax.text(0.45, -y, f"{r[2]:+.3f}  [{r[3]:+.3f}, {r[4]:+.3f}]   p = {r[5]:.3f}",
                    va="center", fontsize=7.8, color=INK)
            ypos.append(-y); yl.append(r[1]); bold.append(False)
        y += 0.3
    ax.set_ylim(-y - 0.4, -0.4)
    ax.axvline(0, color=INK, lw=.8)
    ax.set_yticks(ypos)
    ax.set_yticklabels(yl, fontsize=8.4)
    for t_, b_ in zip(ax.get_yticklabels(), bold):
        if b_:
            t_.set_fontweight("bold")
            t_.set_x(0.62)
    ax.set_xlim(-0.17, 0.85)
    ax.set_xticks([-0.1, 0, 0.1, 0.2, 0.3, 0.4])
    ax.set_xlabel("inflation (naive − source-held AUC), 95% interval")
    ax.grid(axis="x", **GRID)
    ax.set_axisbelow(True)
    ax.plot([], [], "o", color=RED, label="hand-crafted, p < 0.05")
    ax.plot([], [], "o", color=GREY, label="hand-crafted, p ≥ 0.05")
    ax.plot([], [], "D", color=BLUE, label="fine-tuned network (5 seeds)")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.11), ncol=3, fontsize=7.8)
    ax.set_title("Inflation with 95% intervals, by corpus and model", pad=8)
    save(fig, "REV_F_inflation_CI")


def n_group():
    """Tushabe inflation under alternative groupings, including audited repeats."""
    G = ["G1\nsubmitted\n0.55", "G2\n+ audited\nrepeats", "G2b\n+ audited\n(≥ 0.30)",
         "G3\n0.45", "G4\n0.55, no\nmutual rule", "G5\n0.45, no rule\n+ audited"]
    src = [280, 256, 263, 260, 274, 235]
    gr = [(.027, .010, .091), (.032, .019, .105), (.031, .021, .101), (.030, .016, .083),
          (.040, .016, .109), (.037, .025, .123)]
    other = {"grey · logistic": ([.043, .047, .046, .051, .053, .057], BLUE, "s"),
             "colour · forest": ([.034, .033, .033, .030, .035, .032], AMBER, "^"),
             "colour · logistic": ([.090, .089, .096, .084, .097, .098], PURPLE, "D")}
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.4), gridspec_kw={"width_ratios": [1.6, 1]})
    a = ax[0]
    x = np.arange(len(G))
    m = [g[0] for g in gr]
    a.errorbar(x, m, yerr=[[g[0] - g[1] for g in gr], [g[2] - g[0] for g in gr]],
               fmt="o", color=RED, ms=6, capsize=3, lw=1.4, label="grey · forest (95% interval)")
    for lab, (v, c, mk) in other.items():
        a.plot(x, v, mk, color=c, ms=4.5, label=lab, alpha=.9)
    a.set_xticks(x)
    a.set_xticklabels(G, fontsize=7.2)
    a.set_ylabel("inflation (naive − source-held AUC)")
    a.set_ylim(0, 0.135)
    a.legend(frameon=False, fontsize=7.2, loc="upper left", ncol=2)
    a.grid(axis="y", **GRID)
    a.set_axisbelow(True)
    a.set_title("Grouping more repeats raises, never removes, inflation", pad=8)
    tag(a, "a", x=-0.12)
    b = ax[1]
    b.bar(x, src, color=[TEAL] + [GREY] * 5, width=.62, zorder=2)
    for xx, v in zip(x, src):
        b.text(xx, v + 5, str(v), ha="center", fontsize=7.6)
    b.axhline(569, color=GREY, lw=.9, ls=":")
    b.text(-0.3, 560, "569 images", fontsize=7.4, color=GREY, va="top")
    b.set_xticks(x)
    b.set_xticklabels(["G1", "G2", "G2b", "G3", "G4", "G5"], fontsize=8)
    b.set_ylim(0, 620)
    b.set_ylabel("independent sources")
    b.grid(axis="y", **GRID)
    b.set_axisbelow(True)
    b.set_title("Sources under each grouping", pad=8)
    tag(b, "b", x=-0.22)
    fig.tight_layout()
    save(fig, "REV_F_grouping_sensitivity")


def n_resolution():
    """Availability and use of the resolution trace, with the direct test."""
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 3.2), gridspec_kw={"width_ratios": [0.8, 1.55, 1.0]})
    a = ax[0]
    a.bar([0, 1], [0.322, 0.354], color=[AMBER, AMBER], width=.6, zorder=2)
    for i, v in enumerate([0.322, 0.354]):
        a.text(i, v + .012, f"{v:.3f}", ha="center", fontsize=8)
    a.set_xticks([0, 1])
    a.set_xticklabels(["image\nwidth", "file\nsize"])
    a.set_ylim(0, .45)
    a.set_ylabel("balanced confounding index")
    a.grid(axis="y", **GRID)
    a.set_axisbelow(True)
    a.set_title("Present in the files", pad=8)
    tag(a, "a", x=-0.38)
    b = ax[1]
    labs = ["all\nimages", "1000-px\nimages\nonly", "native\nsickle vs\nnormal", "1000-px\nsickle vs\nnormal"]
    vals = [0.905, 0.944, 0.860, 0.938]
    b.bar(range(4), vals, color=[GREY, TEAL, AMBER, TEAL], width=.62, zorder=2)
    for i, v in enumerate(vals):
        b.text(i, v + .004, f"{v:.3f}", ha="center", fontsize=7.8)
    b.set_xticks(range(4))
    b.set_xticklabels(labs, fontsize=7.4)
    b.set_ylim(.8, 1.0)
    b.set_ylabel("detection AUC")
    b.grid(axis="y", **GRID)
    b.set_axisbelow(True)
    b.set_title("Visible, yet native images are harder", pad=8)
    tag(b, "b", x=-0.2)
    c = ax[2]
    v = [-0.001, 0.001]
    lo = [-0.003, -0.000]
    hi = [0.001, 0.001]
    c.bar([0, 1], v, color=[AMBER, GREY], width=.55, zorder=2,
          yerr=[[v[i] - lo[i] for i in range(2)], [hi[i] - v[i] for i in range(2)]], capsize=3)
    c.axhline(0, color=INK, lw=.8)
    c.set_xticks([0, 1])
    c.set_xticklabels(["native\n→ 1000 px", "1000 px\nround trip\n(control)"], fontsize=7.4)
    c.set_ylim(-0.02, 0.02)
    c.set_ylabel("change in P(sickle)")
    c.text(0.5, 0.015, "p = 0.32", ha="center", fontsize=8)
    c.grid(axis="y", **GRID)
    c.set_axisbelow(True)
    c.set_title("Standardising it\nchanges nothing", pad=8)
    tag(c, "c", x=-0.42)
    fig.tight_layout()
    save(fig, "REV_F_resolution_unused")


def n_boxes_chart():
    """Mean change in P(sickle) on the same trained models after editing the boxes."""
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.1), gridspec_kw={"width_ratios": [0.75, 1.9]})
    for k, (title, rows, colr) in enumerate([("Boxes removed (sickle)", BOX_RM, RED),
                                             ("Boxes added (normal images)", BOX_ADD, BLUE)]):
        a = ax[k]
        x = np.arange(len(rows))
        w = .36
        a.bar(x - w / 2, [r[1] for r in rows], w, color=colr, label="boxes edited", zorder=2)
        a.bar(x + w / 2, [r[2] for r in rows], w, color=LIGHT, edgecolor=GREY, lw=.6,
              label="control edit", zorder=2)
        for xx, r in zip(x, rows):
            a.text(xx - w / 2, r[1] + (0.04 if r[1] >= 0 else -0.04), f"{r[1]:+.2f}",
                   ha="center", va="bottom" if r[1] >= 0 else "top", fontsize=7.8,
                   color=colr, fontweight="bold")
        a.axhline(0, color=INK, lw=.8)
        a.set_xticks(x)
        a.set_xticklabels([r[0] for r in rows], fontsize=7.4)
        a.set_ylim(-1.1, 1.1)
        a.set_ylabel("mean change in P(sickle)")
        a.legend(frameon=False, fontsize=7.4, loc="lower left" if k == 1 else "upper right")
        a.grid(axis="y", **GRID)
        a.set_axisbelow(True)
        a.set_title(title, pad=8)
        tag(a, "ef"[k], x=-0.30 if k == 0 else -0.12, y=1.12)
    fig.tight_layout()
    save(fig, "REV_F_box_test_chart")


# (label, edited, control); hand-crafted rows updated from Revision 6
BOX_RM = [("forest\nboxed", -0.154, 0.000),
          ("ResNet-18\nboxed", -0.854, 0.000)]
BOX_ADD = [("forest\nboxed", 0.243, 0.000),
           ("ResNet-18\nboxed", 0.969, 0.025),
           ("forest\nunboxed", 0.046, 0.000),
           ("ResNet-18\nunboxed", 0.115, 0.009),
           ("EffNet-B0\nunboxed", 0.066, 0.014)]
