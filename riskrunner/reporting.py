"""Figures for the report and the dashboard."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

from .pipeline import LABELS, STRATEGIES

NAVY, TEAL, DEEP, AMBER = "#0F1B2D", "#17A589", "#0E7C66", "#E8A33D"
BLUE, GREY, LIGHT = "#2A5C8A", "#6B7785", "#B8C0C8"
STYLE = {
    "random": dict(color=LIGHT, ls="--", lw=2),
    "history": dict(color=GREY, ls="-", lw=2),
    "static_deps": dict(color=BLUE, ls="-", lw=2),
    "ml_risk": dict(color=AMBER, ls="-", lw=2.2),
    "risk_runner": dict(color=DEEP, ls="-", lw=3.4),
}


def _setup() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 11, "axes.spines.top": False,
        "axes.spines.right": False, "axes.edgecolor": "#7A8590", "axes.labelcolor": NAVY,
        "xtick.color": NAVY, "ytick.color": NAVY, "axes.titleweight": "bold",
        "figure.dpi": 150, "savefig.dpi": 200, "savefig.bbox": "tight",
    })


def fig_recall(res: dict, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    for s in STRATEGIES:
        rows = res["base"]["curves_test"][s]
        x = [np.mean(r["energy_fraction"]) * 100 for r in rows]
        arr = np.array([r["test_recall"] for r in rows]) * 100
        ax.plot(x, arr.mean(1), label=LABELS[s], **STYLE[s])
        if s == "risk_runner":
            ax.fill_between(x, arr.min(1), arr.max(1), color=TEAL, alpha=0.18, lw=0)
    ax.axhline(90, color="#7A8590", lw=1, ls=":")
    ax.text(101, 90.8, "90% target", ha="right", va="bottom", fontsize=9, color="#4A5568")
    ax.set_xlabel("Energy spent in the fast lane (% of full suite)")
    ax.set_ylabel("Real failing tests caught (%)")
    ax.set_xlim(0, 101)
    ax.set_ylim(0, 102)
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    ax.set_title("Failures caught against energy spent (test period)")
    fig.savefig(path)
    plt.close(fig)


def fig_carbon(res: dict, path: Path) -> None:
    cd = res["base"]["carbon_detail"]
    base = np.mean([c["baseline_g"] for c in cd])
    fast = np.mean([c["fast_lane_g"] for c in cd])
    night = np.mean([c["nightly_g"] for c in cd])
    fig, ax = plt.subplots(figsize=(5.4, 4.2))
    ax.bar(["Full suite\non every commit"], [base], color=LIGHT, width=0.55)
    ax.bar(["Risk Runner"], [fast], color=DEEP, width=0.55, label="Fast lane (at commit time)")
    ax.bar(["Risk Runner"], [night], bottom=[fast], color=AMBER, width=0.55,
           label="Nightly full run (greenest hour)")
    saving = np.mean([c["co2e_saving"] for c in cd]) * 100
    ax.text(1, fast + night + base * 0.02, f"−{saving:.0f}% CO₂e", ha="center", fontweight="bold",
            color=NAVY)
    ax.set_ylabel("CO₂e over the test period (g)")
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_ylim(0, base * 1.22)
    ax.set_title("Carbon cost, illustrative grid profile")
    fig.savefig(path)
    plt.close(fig)


def fig_triage(res: dict, path: Path) -> None:
    h = res["base"]["headline"]
    names = ["Rerun rule", "Model, with rerun", "Model, no rerun"]
    fq = [h["triage_rule_fq"]["mean"], h["triage_model_fq"]["mean"], h["triage_blind_fq"]["mean"]]
    rc = [h["triage_rule_recall"]["mean"], h["triage_model_recall"]["mean"],
          h["triage_blind_recall"]["mean"]]
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.8))
    cols = [LIGHT, DEEP, AMBER]
    axes[0].bar(names, np.array(fq) * 100, color=cols, width=0.6)
    axes[0].axhline(2, color="#B54A3A", lw=1.2, ls="--")
    axes[0].text(2.4, 2.15, "2% limit", ha="right", fontsize=9, color="#B54A3A")
    axes[0].set_title("Real failures wrongly quarantined (%)", fontsize=10.5)
    axes[1].bar(names, np.array(rc) * 100, color=cols, width=0.6)
    axes[1].set_title("Flaky failures correctly flagged (%)", fontsize=10.5)
    axes[1].set_ylim(0, 105)
    for ax in axes:
        ax.tick_params(axis="x", labelsize=8.5)
    for ax, v in zip(axes, (fq, rc)):
        for i, x in enumerate(v):
            ax.text(i, x * 100 + (0.15 if ax is axes[0] else 1.5), f"{x*100:.1f}", ha="center",
                    fontsize=9, color=NAVY)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_importance(res: dict, path: Path) -> None:
    imp = res["base"]["importance"]
    items = sorted(imp.items(), key=lambda kv: kv[1]["mean"])[-8:]
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    ax.barh([k for k, _ in items], [v["mean"] for _, v in items],
            xerr=[v["std"] for _, v in items], color=TEAL, ecolor=NAVY, capsize=2)
    ax.set_xlabel("Drop in average precision when the feature is shuffled")
    ax.set_title("What the ranker relies on")
    fig.savefig(path)
    plt.close(fig)


def fig_grid(res: dict, path: Path) -> None:
    prof = res["base"]["grid_profile"]
    fig, ax = plt.subplots(figsize=(6.2, 3.2))
    ax.plot(range(24), prof, color=NAVY, lw=2.4)
    g = int(np.argmin(prof))
    ax.scatter([g], [prof[g]], color=AMBER, zorder=3, s=70)
    ax.annotate(f"Nightly run at {g}:00", (g, prof[g]), (g + 1.5, prof[g] - 18), fontsize=9)
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("gCO₂e per kWh")
    ax.set_title("Illustrative grid intensity profile")
    fig.savefig(path)
    plt.close(fig)


def fig_architecture(path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9.0, 4.6))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 53)
    ax.axis("off")

    def box(x, y, w, h, title, sub, fc, ec):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2",
                                    fc=fc, ec=ec, lw=1.4))
        ax.text(x + w / 2, y + h * 0.64, title, ha="center", va="center", fontsize=9.5,
                fontweight="bold", color=NAVY)
        ax.text(x + w / 2, y + h * 0.30, sub, ha="center", va="center", fontsize=7.6, color="#3D4A5C")

    def arrow(x1, y1, x2, y2):
        ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="-|>", color=DEEP, lw=1.6))

    blue, green, amber = ("#E3EEF8", "#B9CFE4"), ("#E3F3EE", "#9FD3C5"), ("#FBEFD9", AMBER)
    box(1, 34, 21, 14, "1 Ingest", "git history,\nJUnit results", *blue)
    box(27, 34, 21, 14, "2 Features", "history, co-failure,\nenergy per test", *blue)
    box(53, 34, 21, 14, "3 Models", "risk ranker (trees)\nflaky triage (logit)", *green)
    box(79, 34, 20, 14, "4 Optimise", "risk per Wh,\nenergy budget", *green)
    for x in (22.4, 48.4, 74.4):
        arrow(x, 41, x + 4.2, 41)
    box(1, 8, 21, 14, "Safety replay", "backtest, go/no-go", "#FFFFFF", "#C9D2CD")
    box(27, 8, 21, 14, "Carbon planner", "fast lane now,\nrest at greenest hour", "#FFFFFF", "#C9D2CD")
    box(53, 8, 21, 14, "Approval gate", "human approves\nskips, quarantines", *amber)
    box(79, 8, 20, 14, "SQLite audit log", "every decision\nrecorded", "#FFFFFF", "#C9D2CD")
    ax.text(1, 50.2, "Pipeline: from history to a selection", fontsize=8.6, color="#4A5568", style="italic")
    ax.text(1, 24.6, "Controls around the pipeline", fontsize=8.6, color="#4A5568", style="italic")
    ax.text(50, 2.5, "FastAPI service and static dashboard sit on top; CI calls them to ask what to run.",
            ha="center", fontsize=8.3, color="#4A5568")
    fig.savefig(path)
    plt.close(fig)


def make_figures(res: dict, out: Path) -> None:
    _setup()
    out.mkdir(parents=True, exist_ok=True)
    fig_recall(res, out / "recall_vs_budget.png")
    fig_carbon(res, out / "carbon.png")
    fig_triage(res, out / "triage.png")
    fig_importance(res, out / "importance.png")
    fig_grid(res, out / "grid_profile.png")
    fig_architecture(out / "architecture.png")


def write_dashboard(res: dict, fig_dir: Path, out: Path) -> None:
    """Write a self-contained HTML dashboard (images embedded as base64)."""
    import base64

    def img(name: str) -> str:
        data = base64.b64encode((fig_dir / name).read_bytes()).decode()
        return f'<img alt="{name}" src="data:image/png;base64,{data}">'

    def pct(m: dict, k: str) -> str:
        return f"{m[k]['mean']*100:.1f}% \u00b1 {m[k]['std']*100:.1f}"

    h = res["base"]["headline"]
    rows = "".join(
        f"<tr><td>{name}</td><td>{x['seeds'].__len__()}</td><td>{pct(x['headline'], 'budget')}</td>"
        f"<td>{pct(x['headline'], 'test_recall')}</td><td>{pct(x['headline'], 'commit_detection')}</td>"
        f"<td>{pct(x['headline'], 'co2e_saving')}</td><td>{x['headline']['go_count']}/{len(x['seeds'])}</td></tr>"
        for name, x in [("base", res["base"]), *res["scenarios"].items()]
    )
    html = f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Risk Runner dashboard</title>
<style>
body{{font-family:system-ui,sans-serif;background:#F5F7F4;color:#0F1B2D;margin:0;padding:24px}}
main{{max-width:1080px;margin:auto}} h1{{margin:0 0 4px}} .sub{{color:#5B6673;margin:0 0 24px}}
.kpis{{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px;margin-bottom:24px}}
.kpi{{background:#fff;border:1px solid #DDE3E0;border-radius:12px;padding:16px}}
.kpi b{{display:block;font-size:28px;color:#0E7C66}} .kpi span{{color:#5B6673;font-size:14px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(420px,1fr));gap:16px}}
.card{{background:#fff;border:1px solid #DDE3E0;border-radius:12px;padding:12px}} img{{max-width:100%}}
table{{border-collapse:collapse;width:100%;background:#fff}} td,th{{border:1px solid #DDE3E0;padding:8px;text-align:left}}
th{{background:#E3F3EE}} .note{{background:#FBEFD9;border:1px solid #E8C98F;border-radius:12px;padding:12px;margin:16px 0}}
</style><main>
<h1>Risk Runner</h1><p class="sub">Measured on a simulated CI history, {len(res['base']['seeds'])} seeds, test period only.</p>
<div class="kpis">
<div class="kpi"><b>{pct(h,'test_recall')}</b><span>real failing tests caught</span></div>
<div class="kpi"><b>{pct(h,'energy_fraction')}</b><span>of full-suite energy used in the fast lane</span></div>
<div class="kpi"><b>{pct(h,'co2e_saving')}</b><span>CO\u2082e saving, illustrative grid profile</span></div>
<div class="kpi"><b>{pct(h,'triage_model_fq')}</b><span>real failures wrongly quarantined (rerun rule: {pct(h,'triage_rule_fq')})</span></div>
</div>
<div class="note">Results come from a simulator with planted structure. They show how the method behaves, not how it will perform on a real codebase.</div>
<div class="grid"><div class="card">{img('recall_vs_budget.png')}</div><div class="card">{img('carbon.png')}</div>
<div class="card">{img('triage.png')}</div><div class="card">{img('importance.png')}</div></div>
<h2>Scenarios</h2>
<table><tr><th>Scenario</th><th>Seeds</th><th>Budget</th><th>Test recall</th><th>Commit detection</th><th>CO\u2082e saving</th><th>Replay GO</th></tr>{rows}</table>
</main></html>"""
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
