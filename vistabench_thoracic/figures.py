"""Results figures, drawn from the benchmark CSV (called by vistabench_thoracic/results_page.py).

    fig1_discrimination_calibration.png   every method and input on every task: AUROC | AUPRC (yes/no) or C-index
                                          (survival), shaded blue, with an orange observed/expected chip on prognostic tasks
    fig2_fusion_pairs.png                 late fusion of each pair of inputs, per task (diagonal: the input alone)
    fig3_runtime.png                      fit and predict seconds per method, and embedding time per encoder
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402

PROG_BIN = ["mortality_1mo", "mortality_6mo", "mortality_12mo", "radiation_therapy"]
SURV = ["mortality_time_to_event"]
DIAG = ["lung_pleural_metastasis", "egfr_inhibitor", "lung_resection"]
SHORT = {"mortality_1mo": "Mortality\n1 month", "mortality_6mo": "Mortality\n6 months",
         "mortality_12mo": "Mortality\n12 months", "radiation_therapy": "Radiation\ntherapy\n12 months",
         "mortality_time_to_event": "Mortality\n(time to\nevent)", "lung_pleural_metastasis": "Lung or pleural\nmetastasis",
         "egfr_inhibitor": "EGFR\ninhibitor\n(EGFR proxy)", "lung_resection": "Lung\nresection"}
INPUTS = ["clinical", "report_gatortron", "ct_merlin"]
LABEL = {"clinical": "Clinical (EHR variables)", "report_merlin": "Radiology report impression (Merlin)",
         "report_gatortron": "Radiology report impression (GatorTron)", "ct_merlin": "CT (Merlin)"}
SHORT_IN = {"clinical": "Clinical", "report_merlin": "Impression\n(Merlin)", "report_gatortron": "Impression\n(GatorTron)",
            "ct_merlin": "CT\n(Merlin)"}
COLOR = {"clinical": "#d94545", "report_merlin": "#1a9e77", "report_gatortron": "#0f6b52", "ct_merlin": "#2b7bd6"}
GREY, DARK = "#6b6b6b", "#1a1a1a"
CMAP = plt.get_cmap("Blues")
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})


def _shade(v, lo=0.5, hi=0.9):
    return CMAP(0.08 + 0.85 * float(np.clip((v - lo) / (hi - lo), 0, 1)))


def _ink(v, lo=0.5, hi=0.9):
    return "white" if (v - lo) / (hi - lo) > 0.55 else DARK


def _f(v, d=2):
    s = f"{v:.{d}f}"
    return s[1:] if s.startswith("0.") else s.replace("-0.", "-.")


def _test_counts(task_dir: Path, task: str) -> str:
    p = task_dir / f"{task}.parquet"
    if not p.exists():
        return ""
    x = pd.read_parquet(p)
    te = x[x.split == "test"]
    pos = int(te["event"].sum()) if "event" in x else int(te["label"].sum())
    return f"test {len(te)} / {pos}"


def _rows(d: pd.DataFrame) -> list[tuple[str, str, str]]:
    """(section, method key, input) rows present in the results."""
    have = set(d.inputs)
    rows = []
    for m, sec in (("XGBoost", "XGBoost"), ("probe", "Linear probe (yes/no)\nCox (time to event)"), ("KNN", "KNN")):
        for i in INPUTS:
            if m == "XGBoost" and i != "clinical":
                continue
            if i in have:
                rows.append((sec, m, i))
    rows += [("Multimodal", "Cooperative learning", "all"), ("Multimodal", "Late fusion", "all")]
    return rows


def _pick(d: pd.DataFrame, task: str, method: str, inp: str) -> pd.Series | None:
    s = d[d.task == task]
    if method == "probe":
        s = s[s.method.isin(["Linear probe", "Cox (elastic net)"]) & (s.inputs == inp)]
    elif inp == "all":  # the combination of every input the task uses
        s = s[s.method == method]
        s = s[s.inputs.str.count(r"\+") == s.inputs.str.count(r"\+").max()] if len(s) else s
    else:
        s = s[(s.method == method) & (s.inputs == inp)]
    return None if s.empty else s.iloc[0]


def _row_labels(ax, rows, y0, h, x_label):
    prev = None
    for k, (sec, m, i) in enumerate(rows):
        y = y0 - k * h
        if sec != prev:
            ax.text(0.0, y, sec, ha="left", va="center", color=GREY, fontweight="bold", fontsize=9)
            if prev is not None:
                ax.plot([0, 1], [y + h / 2, y + h / 2], color="#dddddd", lw=0.8, transform=ax.get_yaxis_transform())
            prev = sec
        if i == "all":
            txt, col = f"{m} (all inputs)", DARK
        else:
            txt, col = LABEL[i], COLOR[i]
        ax.text(x_label, y, txt, ha="right", va="center", color=col, fontsize=9)
        if i != "all":
            ax.add_patch(Rectangle((x_label + 0.08, y - h * 0.32), 0.07, h * 0.64, color=COLOR[i]))


def fig_discrimination(d: pd.DataFrame, task_dir: Path, out: Path) -> None:
    rows = _rows(d)
    groups = [("Prognostic, yes/no\nAUROC | AUPRC", [t for t in PROG_BIN if t in set(d.task)]),
              ("Prognostic, survival\nC-index", [t for t in SURV if t in set(d.task)]),
              ("Diagnostic, yes/no\nAUROC | AUPRC", [t for t in DIAG if t in set(d.task)])]
    cw, h, x0, gap = 1.25, 0.8, 4.6, 0.25
    cols, x = [], x0
    for g, ts in groups:
        for t in ts:
            cols.append((g, t, x))
            x += cw
        x += gap
    fig_w, top = x * 1.05 + 0.3, 2.3
    fig, ax = plt.subplots(figsize=(fig_w * 1.0, (len(rows) * h + top + 0.6) * 1.0))
    ax.set_xlim(0, x + 0.2)
    ax.set_ylim(-(len(rows) - 1) * h - 0.7, top + 0.3)
    ax.axis("off")
    for g, ts in groups:
        xs = [c[2] for c in cols if c[1] in ts]
        if not xs:
            continue
        ax.text((xs[0] + xs[-1] + cw) / 2 - 0.03, top - 0.15, g, ha="center", va="top", color=GREY, fontweight="bold")
        ax.plot([xs[0], xs[-1] + cw - 0.06], [top - 0.78] * 2, color="#cccccc", lw=1)
    for g, t, cx in cols:
        ax.text(cx + cw / 2 - 0.03, top - 0.9, SHORT[t], ha="center", va="top", fontsize=8.5)
        ax.text(cx + cw / 2 - 0.03, 0.5, _test_counts(task_dir, t), ha="center", va="center", fontsize=7.5, color=GREY)
    _row_labels(ax, rows, 0, h, x0 - 0.35)
    for g, t, cx in cols:
        surv = t in SURV
        vals = []
        for k, (sec, m, i) in enumerate(rows):
            r = _pick(d, t, m, i)
            if r is None or (surv and m in ("XGBoost", "KNN", "Cooperative learning")):
                continue
            v = r["c_index"] if surv else r["auroc"]
            vals.append((v, k))
            ax.add_patch(FancyBboxPatch((cx, -k * h - h * 0.42), cw - 0.06, h * 0.84,
                                        boxstyle="round,pad=0,rounding_size=0.04", color=_shade(v), lw=0))
            txt = _f(v) if surv else f"{_f(v)} | {_f(r['auprc'])}"
            oe = r.get("o_e_12mo") if surv else r.get("o_e")
            if t in DIAG or oe is None or pd.isna(oe):  # diagnostic tasks: no calibration
                ax.text(cx + cw / 2 - 0.03, -k * h, txt, ha="center", va="center", color=_ink(v), fontsize=8.5)
                continue
            ax.text(cx + cw / 2 - 0.03, -k * h + h * 0.17, txt, ha="center", va="center", color=_ink(v), fontsize=8.5)
            strength = float(np.clip(abs(np.log(oe)) / np.log(2.5), 0.12, 1))
            ax.add_patch(FancyBboxPatch((cx + cw / 2 - 0.3, -k * h - h * 0.33), 0.54, h * 0.3,
                                        boxstyle="round,pad=0,rounding_size=0.05", lw=0,
                                        color=plt.get_cmap("Oranges")(0.25 + 0.6 * strength)))
            ax.text(cx + cw / 2 - 0.03, -k * h - h * 0.18, f"{oe:.2f}", ha="center", va="center", fontsize=7.5,
                    color="white" if strength > 0.55 else DARK)
        if vals:
            v, k = max(vals)
            ax.add_patch(FancyBboxPatch((cx, -k * h - h * 0.42), cw - 0.06, h * 0.84,
                                        boxstyle="round,pad=0,rounding_size=0.04", fill=False, ec=DARK, lw=2))
    ax.add_patch(Rectangle((x0, top - 0.02), 0.22, 0.16, color=_shade(0.8), clip_on=False))
    ax.text(x0 + 0.3, top + 0.06, "discrimination: AUROC, or C-index (shade); AUPRC after the bar", va="center", fontsize=8)
    ax.add_patch(Rectangle((x0 + 4.6, top - 0.02), 0.22, 0.16, color="#f07a2a", clip_on=False))
    ax.text(x0 + 4.9, top + 0.06, "calibration: observed / expected events (1 is calibrated; below 1: risks too high)",
            va="center", fontsize=8)
    ax.text(0, -(len(rows) - 1) * h - 0.6, "test n / positives (events) under each task  ·  best discrimination per task "
            "outlined  ·  calibration chip on prognostic tasks (time to event: at 12 months); none on diagnostic tasks  "
            "·  blank: input not used, or method not defined for time to event", fontsize=7.5, color=GREY)
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_fusion_pairs(d: pd.DataFrame, task_dir: Path, out: Path) -> None:
    tasks = [t for t in PROG_BIN + SURV + DIAG if t in set(d.task)]
    ncol = 4
    nrow = int(np.ceil(len(tasks) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.0 * ncol, 4.0 * nrow))
    for ax in np.ravel(axes):
        ax.axis("off")
    for ax, t in zip(np.ravel(axes), tasks):
        s = d[d.task == t]
        surv = t in SURV
        metric = "c_index" if surv else "auroc"
        single = {}
        for i in INPUTS:
            if surv:
                r = s[(s.method == "Cox (elastic net)") & (s.inputs == i)]
            elif i == "clinical":  # the clinical fusion member is the XGBoost baseline
                r = s[(s.method == "XGBoost") & (s.inputs == i)]
            else:
                r = s[(s.method == "Linear probe") & (s.inputs == i)]
            if len(r):
                single[i] = float(r[metric].iloc[0])
        ins = [i for i in INPUTS if i in single]
        n = len(ins)
        fus = s[s.method == "Late fusion"].set_index("inputs")[metric]
        vals = {}
        for a in range(n):
            for b in range(a + 1):
                key = ins[a] if a == b else "+".join(sorted([ins[a], ins[b]], key=INPUTS.index))
                v = single[ins[a]] if a == b else fus.get(key, np.nan)
                vals[(a, b)] = v
        best = max(vals, key=lambda k: -1 if pd.isna(vals[k]) else vals[k])
        for (a, b), v in vals.items():
            if pd.isna(v):
                continue
            ax.add_patch(Rectangle((b, n - 1 - a), 0.94, 0.94, color=_shade(v)))
            ax.text(b + 0.47, n - 1 - a + 0.47, _f(v), ha="center", va="center", color=_ink(v), fontsize=10,
                    fontweight="bold" if (a, b) == best else None)
            if a == b:
                ax.add_patch(Rectangle((b + 0.03, n - 1 - a + 0.03), 0.88, 0.88, fill=False, ec=COLOR[ins[a]], lw=2.2))
            if (a, b) == best:
                ax.add_patch(Rectangle((b - 0.02, n - 1 - a - 0.02), 0.98, 0.98, fill=False, ec=DARK, lw=2.2))
        for a, i in enumerate(ins):
            ax.text(-0.1, n - 1 - a + 0.47, SHORT_IN[i].replace("\n", " "), ha="right", va="center", color=COLOR[i],
                    fontsize=8.5)
            ax.text(a + 0.6, -0.1, SHORT_IN[i].replace("\n", " "), ha="right", va="top", color=COLOR[i], fontsize=8,
                    rotation=35, rotation_mode="anchor")
        allk = "+".join(ins)
        foot = f" · all {n} fused {_f(fus[allk])}" if n > 2 and allk in fus.index else ""
        ax.set_title(f"{SHORT[t].replace(chr(10), ' ')}\n{'C-index' if surv else 'AUROC'} · {_test_counts(task_dir, t)}{foot}",
                     fontsize=9.5, loc="left")
        ax.set_xlim(-1.9, max(n, 3) + 0.1)
        ax.set_ylim(-1.6, max(n, 3) + 0.1)
        ax.set_aspect("equal")
    fig.text(0.01, 0.0, "Diagonal (coloured outline): the input alone (clinical: XGBoost; report impression: linear probe; "
             "time to event: Cox). Off-diagonal: equal-weight late fusion of the two. Black outline: best in the task.",
             fontsize=8, color=GREY)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_runtime(d: pd.DataFrame, meta: dict, out: Path) -> None:
    order = ["XGBoost", "Linear probe", "KNN", "Cox (elastic net)", "Cooperative learning", "Late fusion"]
    g = d[d.method.isin(order)].groupby("method")[["fit_s", "predict_s"]].median().reindex(order).dropna(how="all")
    emb = meta.get("embeddings", {})
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.4), gridspec_kw={"width_ratios": [1.6, 1]})
    y = np.arange(len(g))[::-1]
    a1.barh(y + 0.18, g.fit_s.clip(lower=1e-3), height=0.34, color=_shade(0.85), label="fit (incl. choosing settings)")
    a1.barh(y - 0.18, g.predict_s.clip(lower=1e-3), height=0.34, color=_shade(0.62), label="predict (test CTs)")
    sec = lambda v: "under 1 ms" if v < 1e-3 else (f"{v:.3f} s" if v < 1 else f"{v:.1f} s")
    for yy, f, p, name in zip(y, g.fit_s, g.predict_s, g.index):
        a1.text(max(f, 1e-3) * 1.15, yy + 0.18, sec(f) + (" (nothing to fit)" if name == "Late fusion" else ""),
                va="center", fontsize=7.5)
        a1.text(max(p, 1e-3) * 1.15, yy - 0.18, sec(p), va="center", fontsize=7.5)
    a1.set_yticks(y, g.index)
    a1.set_xscale("log")
    a1.set_xlim(1e-3, 300)
    a1.set_xlabel("seconds (median over tasks and inputs; log scale)")
    a1.set_title("Fit and predict time per method", loc="left", fontsize=10, fontweight="bold")
    a1.legend(frameon=False, fontsize=7.5, loc="lower right")
    for s in ("top", "right"):
        a1.spines[s].set_visible(False)
    names = [k for k in INPUTS if k in emb]
    yy = np.arange(len(names))[::-1]
    a2.barh(yy, [emb[k]["seconds"] / 60 for k in names], color=[COLOR[k] for k in names], height=0.5)
    for y_, k in zip(yy, names):
        m = emb[k]
        hw = m["hardware"].get("gpu") or f"{m['hardware']['cpu_cores']}-core CPU"
        a2.text(m["seconds"] / 60 * 1.02, y_, f"{m['seconds'] / 60:.0f} min ({m['rows']:,} {'CTs' if k == 'ct_merlin' else 'reports'}, {hw})",
                va="center", fontsize=7.5)
    a2.set_yticks(yy, [LABEL[k] for k in names])
    a2.set_xlim(0, max([emb[k]["seconds"] / 60 for k in names] + [1]) * 1.9)
    a2.set_xlabel("minutes")
    a2.set_title("Embedding time per input", loc="left", fontsize=10, fontweight="bold")
    for s in ("top", "right"):
        a2.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def write_all(csv: str | Path, out_dir: str | Path, task_dir: str | Path = "data/labels/tasks") -> list[str]:
    d = pd.read_csv(csv)
    meta = json.loads(Path(csv).with_suffix(".meta.json").read_text())
    out_dir, task_dir = Path(out_dir), Path(task_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    names = ["fig1_discrimination_calibration.png", "fig2_fusion_pairs.png", "fig3_runtime.png"]
    fig_discrimination(d, task_dir, out_dir / names[0])
    fig_fusion_pairs(d, task_dir, out_dir / names[1])
    fig_runtime(d, meta, out_dir / names[2])
    return names
