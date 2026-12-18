"""Anytime curves of E16: coverage C_q against wall time per method, one figure per saved setting.
Hollow markers where the sampled bad fraction exceeds 0.01 (the set is not a valid inner set there)."""
import json, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "figures"); os.makedirs(OUT, exist_ok=True)
STY_ALL = {  # fixed slot order, secondary encoding by marker and dash
    "steer": ("this paper (Algorithm 1)", "#2a78d6", "o", "-"),
    "hyb":   ("hybrid (hyb)", "#2a78d6", "o", "-"),
    "hyb2":  ("hybrid, probe pool (hyb2)", "#eb6834", "s", "-"),
    "sobol": ("Sobol starts", "#1baf7a", "^", "--"),
    "cont":  ("continuation", "#eda100", "v", "--"),
    "box":   ("box [Zimmermann]", "#e87ba4", "D", ":"),
    "lse":   ("GP-LSE, certified", "#7d4cc2", "P", "-."),
    "lseopt": ("GP-LSE, optimistic", "#008300", "x", ":"),
}
STY = {k: STY_ALL[k] for k in os.environ.get("FIG_E16_KEYS", "steer,box,lse,lseopt").split(",")}


def tag(r):
    return f"N{r['N']}_{r['spring']}_eps{r['epsf']}"


BADTOL = 0.01  # an output with a larger sampled bad fraction is not a valid inner set


def validity(cv):
    """time of the first valid nonempty output, share of the run spent invalid, largest bad fraction"""
    ts = [p["t"] for p in cv]; bad = [p.get("bad") for p in cv]
    c = [p["C_q"]["0.5"] if p.get("C_q") else 0.0 for p in cv]
    fv = next((t for t, b, ci in zip(ts, bad, c) if b is not None and b <= BADTOL and ci > 0), None)
    tin = sum(ts[i + 1] - ts[i] for i in range(len(ts) - 1) if bad[i] is not None and bad[i] > BADTOL)
    span = ts[-1] - ts[0] if len(ts) > 1 else 0.0
    bv = [b for b in bad if b is not None]
    return fv, (tin / span if span else 0.0), (max(bv) if bv else None)


def plot(r, qs=("0.5", "0.1")):
    fig, axs = plt.subplots(1, len(qs) + 1, figsize=(3.3 * (len(qs) + 1), 3.2))
    for j, q in enumerate(qs):
        ax = axs[j]
        for k, (lab, col, mk, ls) in STY.items():
            cv = r["curves"].get(k)
            if not cv: continue
            t = [p["t"] for p in cv]
            raw = [p["C_q"][q] if p.get("C_q") else 0.0 for p in cv]
            bad = [p.get("bad") for p in cv]
            inval = [b is not None and b > BADTOL for b in bad]
            val = [0.0 if iv else ci for ci, iv in zip(raw, inval)]
            ax.plot(t, val, ls, color=col, lw=1.5, label=lab)
            for ti, ci, vi, iv in zip(t, raw, val, inval):
                if iv:  # raw coverage of an invalid output: hollow, not credited
                    ax.plot(ti, ci, mk, ms=5, color=col, mfc="white", mew=1.0, alpha=0.8)
                else:
                    ax.plot(ti, vi, mk, ms=5, color=col, mew=1.2)
        ax.set_xscale("log"); ax.set_xlabel("wall time (s)")
        ax.set_title(f"valid coverage $C_{{{q}}}$", fontsize=9)
        ax.set_ylim(-0.02, 1.0)
        ax.grid(alpha=0.25, lw=0.5)
        for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
    axs[0].set_ylabel("share of reference points")
    ax = axs[-1]
    for k, (lab, col, mk, ls) in STY.items():
        cv = r["curves"].get(k)
        if not cv: continue
        pts = [(p["t"], p["bad"]) for p in cv if p.get("bad") is not None]
        if not pts: continue
        ax.plot(*zip(*pts), ls, color=col, lw=1.5, marker=mk, ms=4, label=lab)
    ax.axhline(BADTOL, color="#888888", lw=0.8, ls=":")
    ax.set_xscale("log"); ax.set_xlabel("wall time (s)")
    ax.set_title("bad fraction of the output", fontsize=9)
    ax.grid(alpha=0.25, lw=0.5)
    for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=7, frameon=False, loc="lower center", ncol=len(l))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    p = os.path.join(OUT, f"e16_anytime_{tag(r)}.pdf"); fig.savefig(p); fig.savefig(p[:-3] + "png", dpi=150)
    plt.close(fig); return p


if __name__ == "__main__":
    R = json.load(open(os.path.join(HERE, "results", "e16.json")))
    for r in R:
        print(plot(r))
        for k in STY:
            if r["curves"].get(k):
                fv, sh, mb = validity(r["curves"][k])
                print(f"  {k:7s} first valid {fv if fv is None else round(fv,1)} s, invalid share {sh:.2f}, max bad {mb}")
