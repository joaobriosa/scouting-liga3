"""Six 1080x1080 PNG slides for a LinkedIn carousel (reports/figures/), English labels.

    python scripts/make_figures.py            # after rank_season.py and destinations_next.py
    python scripts/make_figures.py --names    # + slide 6 (player names) in reports/named/

Carousel order (slide number in the corner):
1) e: 2026/27 partial step-up rate by score decile (Liga 3 2025/26, non-B; from
   data/processed/destinations_2026_27.parquet, same population as the report);
2) d: precision in the top 20 of the test (2023/24): c) vs. age + minutes vs.
   minutes only, with the random baseline (test_predictions.parquet, reading 4: backtest corrigido);
3) a: step-up rate by quartile of % of team minutes;
4) b: predicted probability by age for a player with 80% of the minutes
   (final model c), averaged over the training players: the age effect at
   equal minutes;
5) c: step-up rate, B teams vs. the rest;
6) f: highest-scored player of each of the 18 non-B teams of 2025/26 (named
   players: only with --names, to reports/named/, which git ignores).

Rise = subiu_individual (>= 450 league minutes in Liga 2 / I Liga or a league
with Opta rating >= Liga Portugal 2 at another club, in s+1/s+2), labelled seasons
2021/22-2023/24, rows with the label observed.

Style for a phone screen: one-line conclusion titles, no y axis where bars carry
their value, large type, one highlight colour (blue vs. grey, checked for
contrast and colour blindness).
"""

from __future__ import annotations

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from scouting import config  # noqa: E402
from scouting.model import TARGET, precision_at_k  # noqa: E402

sys.path.insert(0, str(config.PROJECT_ROOT / "scripts"))
from rank_season import LABELLED, RANK_SEASON, ranked, train_final  # noqa: E402

OUT = config.PROJECT_ROOT / "reports" / "figures"
NAMED = config.PROJECT_ROOT / "reports" / "named"  # git-ignored
N_SLIDES = 6
KICKER = "LIGA 3 · SCOUTING MODEL"
SOURCE = "Data: zerozero.pt · league strength: Opta Power Rankings"
RISE = ("Step up = ≥ 450 min in Liga Portugal, Liga Portugal 2 or a foreign league of equal "
        "level, at another club, in the next 2 seasons.")
# Blue vs. grey: blue 6.8:1 on the background, 2.9:1 against the grey (2.5-3.0:1
# under protanopia, deuteranopia and tritanopia simulation).
FOCUS, MUTED = "#1a56b0", "#a8a69f"
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#d9d7d2", "#fcfcfb"
POS = {"GK": "GK", "DF": "DF", "MF": "MF", "FW": "FW"}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 30, "axes.edgecolor": GRID,
    "axes.labelcolor": INK2, "xtick.color": INK, "ytick.color": INK2,
    "xtick.labelsize": 34, "ytick.labelsize": 26,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
})


def pct(x: float) -> str:
    return f"{100 * x:.0f}%"


def wrap(fig, text: str, **kw) -> str:
    """Greedy word wrap to the 0.90 content width, measured with the renderer."""
    r, limit = fig.canvas.get_renderer(), 0.90 * fig.bbox.width
    probe = fig.text(0, 0, "", **kw)
    lines = []
    for para in text.split("\n"):
        line = ""
        for w in para.split(" "):  # keeps non-breaking spaces
            probe.set_text(f"{line} {w}".strip())
            if line and probe.get_window_extent(r).width > limit:
                lines.append(line)
                line = w
            else:
                line = f"{line} {w}".strip()
        lines.append(line)
    probe.remove()
    return "\n".join(lines)


def figure(slide: int, title: str, subtitle: str, note: str | None = RISE, below: float = 0.07,
           axes: bool = True, title_lines: int = 2):
    """Common header (kicker, slide number, title, subtitle) and footer. `below`
    = room for the x tick labels / x label under the axes (figure fraction)."""
    fig = plt.figure(figsize=(10.8, 10.8), dpi=100)
    r = fig.canvas.get_renderer()
    fig.text(0.05, 0.955, KICKER, fontsize=20, weight="bold", color=FOCUS, va="top")
    fig.text(0.95, 0.955, f"{slide}/{N_SLIDES}", fontsize=20, weight="bold", color=INK2, va="top", ha="right")
    for size in range(48, 35, -2):  # largest title that fits in `title_lines` lines
        kw = dict(fontsize=size, weight="bold", color=INK, va="top", linespacing=1.1)
        text = wrap(fig, title, **kw)
        if text.count("\n") < title_lines:
            break
    t = fig.text(0.05, 0.905, text, **kw)
    y = t.get_window_extent(r).y0 / fig.bbox.height - 0.025
    kw = dict(fontsize=28, color=INK2, va="top", linespacing=1.3)
    s = fig.text(0.05, y, wrap(fig, subtitle, **kw), **kw)
    top = s.get_window_extent(r).y0 / fig.bbox.height - 0.04
    kw = dict(fontsize=19, color=INK2, va="bottom", linespacing=1.35)
    f = fig.text(0.05, 0.03, wrap(fig, SOURCE if note is None else f"{note}\n{SOURCE}", **kw), **kw)
    foot = f.get_window_extent(r).y1 / fig.bbox.height
    if not axes:
        return fig, top, foot
    bottom = foot + 0.03 + below
    ax = fig.add_axes([0.05, bottom, 0.90, top - bottom])
    ax.tick_params(length=0, pad=12)
    return fig, ax


def bars(ax, labels, values, colors, show=None):
    """Bars labelled with their value; no y axis."""
    x = np.arange(len(values))
    ax.bar(x, values, width=0.62, color=colors)
    top = max(values)
    for i, v in enumerate(values):
        if show is None or i in show:
            ax.text(i, v + top * 0.03, pct(v), ha="center", va="bottom", fontsize=48, weight="bold", color=INK)
    ax.set_xticks(x, labels)
    ax.set_yticks([])
    ax.set_ylim(0, top * 1.25)
    ax.set_xlim(-0.6, len(values) - 0.4)
    ax.spines["bottom"].set_color("#b9b7b0")


def guide(ax, y: float, text: str, x0: float, x1: float, tx: float, va: str = "bottom") -> None:
    """Dashed reference line with a label on it (va="bottom") or at its end (va="center")."""
    ax.plot([x0, x1], [y, y], ls=(0, (6, 4)), lw=3, color=INK, zorder=3)
    ax.text(tx, y, text, ha="left", va=va, fontsize=28, weight="bold", color=INK, zorder=4,
            linespacing=1.15, bbox=dict(facecolor=SURFACE, edgecolor="none", pad=4))


def table(fig, r: pd.DataFrame, top: float, bottom: float, pos: dict, cols: list) -> None:
    """One row per team: team, player (bold), position, age, % of minutes."""
    h = (top - bottom) / (len(r) + 1)
    for x, name, ha in cols:
        fig.text(x, top - h / 2 - 0.007, name, fontsize=20, weight="bold", color=INK2, ha=ha, va="baseline")
    fig.add_artist(plt.Line2D([0.04, 0.96], [top - h] * 2, color=INK2, lw=1.5))
    for i, row in enumerate(r.itertuples()):
        y = top - h * (i + 1.5)
        if i % 2 == 0:
            fig.add_artist(plt.Rectangle((0.04, y - h / 2), 0.92, h, color="#f0efeb", zorder=0))
        cells = [row.clube_principal, row.jogador, pos.get(row.position_model, "—"),
                 f"{int(row.age)}", f"{row.pct_team_minutes:.0f}%"]
        for j, ((x, _, ha), v) in enumerate(zip(cols, cells)):
            fig.text(x, y - 0.0075, v, fontsize=22, ha=ha, va="baseline", color=INK,
                     weight="bold" if j == 1 else "normal")


def save(fig, name: str, out=OUT) -> None:
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / name, facecolor=SURFACE)
    plt.close(fig)
    print(out / name)


def decile_rates(df: pd.DataFrame, model) -> tuple[pd.Series, float, float]:
    """Same population and deciles as destinations_next.py (section b)."""
    d = pd.read_parquet(config.PROCESSED_DIR / "destinations_2026_27.parquet")
    r = ranked(df, model).drop(columns=["subiu_individual"])
    e = r.merge(d[["player_source_id", "subiu_individual", "subiu_com_propria_equipa"]],
                on="player_source_id", how="left")
    e = e[~e["subiu_com_propria_equipa"].astype(bool)].copy()
    e["y"] = e["subiu_individual"].astype(int)
    e["decil"] = pd.qcut(e["score"].rank(method="first"), 10, labels=range(1, 11))
    rate = e.groupby("decil", observed=True)["y"].mean()
    top = e["decil"] == 10
    return rate, e.loc[top, "y"].mean(), e.loc[~top, "y"].mean()


def main() -> int:
    df = pd.read_parquet(config.PROCESSED_DIR / "features.parquet")
    model, C, train = train_final(df)  # non-B, labelled seasons, label observed
    n_seasons = f"{LABELLED[0]} to {LABELLED[-1]}"

    # 1) e: partial 2026/27 result by score decile
    rate, top, rest = decile_rates(df, model)
    fig, ax = figure(1, f"{round(10 * top):.0f} in 10 of the model's top 10% have already stepped up",
                     f"In the other 90%, only {pct(rest)}. 2026/27 season half-way: partial result.",
                     note=f"Players of non-reserve Liga 3 teams in {RANK_SEASON}. Step up = already at a club in "
                          "Liga Portugal, Liga Portugal 2 or a foreign league of equal level in 2026/27, "
                          "other than the 2025/26 club.", below=0.11)
    bars(ax, [str(i) for i in range(1, 11)], rate.to_numpy(), [MUTED] * 9 + [FOCUS], show={9})
    guide(ax, rest, f"average: {pct(rest)}", -0.45, 8.45, -0.45)
    ax.tick_params(axis="x", labelsize=30)
    ax.set_xlabel("Model score decile (1 = lowest · 10 = highest)", fontsize=24, labelpad=10)
    save(fig, "e_step_up_by_decile_2026_27.png")

    # 2) d: precision in the top 20 of the test season, with the random baseline
    t = pd.read_parquet(config.PROCESSED_DIR / "test_predictions.parquet")
    t = t[t["y_main"].notna()]
    vals = [precision_at_k(t["y_main"], t[c], 20) for c in ("p_a", "p_b", "p_c")]
    base = t["y_main"].mean()
    # Title from the value (it was hard-coded "Half" for reading 3).
    fig, ax = figure(2, f"{round(20 * vals[2])} of the model's top 20 stepped up",
                     f"By chance: {pct(base)}. Backtest on 2023/24, a season left out of training "
                     "(trained on 2021/22; non-reserve teams).", below=0.11)
    bars(ax, ["Minutes\nonly", "Age +\nminutes", "Full\nmodel"], vals, [MUTED, MUTED, FOCUS])
    ax.set_xlim(-0.6, 3.3)
    guide(ax, base, f"by chance\n{pct(base)}", -0.5, 2.42, 2.5, va="center")
    save(fig, "d_precision_top20_test.png")

    # 3) a: step-up rate by quartile of % of minutes
    q = pd.qcut(train["pct_team_minutes"], 4)
    rate = train.groupby(q, observed=True)[TARGET].mean()
    edges = [max(iv.left, 0) for iv in rate.index] + [rate.index[-1].right]
    labels = [f"{a:.0f}–{b:.0f}%" for a, b in zip(edges[:-1], edges[1:])]
    ratio = rate.iloc[-1] / rate.iloc[0]
    print(f"quartiles: Q4/Q1 = {ratio:.2f}")
    fig, ax = figure(3, f"Players with over {edges[3]:.0f}% of the minutes step up {ratio:.0f}× more",
                     f"Liga 3, non-reserve teams, {n_seasons}", below=0.11)
    bars(ax, labels, rate.to_numpy(), [MUTED, MUTED, MUTED, FOCUS])
    ax.tick_params(axis="x", labelsize=30)
    ax.set_xlabel("Share of team minutes played", fontsize=24, labelpad=10)
    save(fig, "a_step_up_by_minutes_quartile.png")

    # 4) b: partial dependence on age with 80% of the minutes
    lo, hi = np.percentile(train["age"], [5, 95])
    ages = np.arange(np.floor(lo), np.ceil(hi) + 0.01, 0.25)
    probs = np.array([model.predict_proba(train.assign(age=a, pct_team_minutes=80.0))[:, 1].mean()
                      for a in ages])
    p = {a: probs[np.argmin(abs(ages - a))] for a in (20, 24, 28)}
    print(f"age: p20/p28 = {p[20] / p[28]:.2f}")
    ratio_age = f"{p[20] / p[28]:.1f}"  # was hard-coded "almost 3×"
    fig, ax = figure(4, f"At 20, {ratio_age}× the chance of a 28-year-old",
                     "Same minutes (starter, 80%): probability of stepping up predicted by the model.",
                     below=0.11)
    ax.plot(ages, probs, color=FOCUS, linewidth=6, solid_capstyle="round")
    for a, v in p.items():
        ax.plot(a, v, "o", ms=20, color=FOCUS, mec=SURFACE, mew=3, zorder=3)
        ax.annotate(f"age {a}: {pct(v)}", (a, v), xytext=(18, 14), textcoords="offset points",
                    fontsize=34, weight="bold", color=INK)
    ax.set_ylim(0, 0.5)
    ax.set_yticks([])
    ax.spines["bottom"].set_color("#b9b7b0")
    ax.set_xticks(range(20, 35, 2))
    ax.tick_params(axis="x", labelsize=28)
    ax.set_xlabel("Age", fontsize=24, labelpad=10)
    save(fig, "b_probability_by_age.png")

    # 5) c: B teams vs the rest (labelled seasons, label observed)
    lab = df[df["season"].isin(LABELLED) & df["target_observed_individual"].astype(bool)].copy()
    lab[TARGET] = lab[TARGET].astype(int)
    g = lab.groupby(lab["is_b_team"].astype(bool))[TARGET].mean()
    print(f"B teams: B/rest = {g[True] / g[False]:.2f}")
    fig, ax = figure(5, f"Reserve-team players step up {g[True] / g[False]:.0f}× more",
                     f"Liga 3, {n_seasons}")
    bars(ax, ["Reserve teams", "Other teams"], [g[True], g[False]], [FOCUS, MUTED])
    save(fig, "c_step_up_reserve_teams.png"
)

    if "--names" not in sys.argv[1:]:
        return 0
    # 6) f: highest-scored player of each non-B team of the ranking season (named players:
    # reports/named/, kept out of the repository)
    r = ranked(df, model).drop_duplicates("clube_principal")  # sorted by score
    fig, top, foot = figure(6, "Each team's strongest profile",
                            f"Highest model score in each non-reserve team, Liga\u00a03 {RANK_SEASON}",
                            note="Score = predicted probability of stepping up. Highest to lowest.",
                            axes=False, title_lines=1)
    table(fig, r, top, foot + 0.025, POS,
          [(0.05, "Team", "left"), (0.34, "Player", "left"), (0.70, "Pos.", "center"),
           (0.79, "Age", "center"), (0.95, "% min.", "right")])
    save(fig, "f_strongest_profile_by_team.png", NAMED)
    return 0


if __name__ == "__main__":
    sys.exit(main())
