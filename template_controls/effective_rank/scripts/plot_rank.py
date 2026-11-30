"""Plot layer-wise effective-rank changes under independent assignments."""
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main():
    data = pd.read_csv(ROOT / "results/rank_summary.csv")
    data = data[data.condition.eq("independent")].copy()
    data["series"] = data.checkpoint.map({"infonce_01_e4": "InfoNCE", "sigreg_01_e4": "SIGReg"}) + " / " + data.pooling.map({"cls": "CLS", "mean": "Mean"})
    plot = data.pivot(index="language", columns="series", values="rank_shift").reindex(["en", "ar", "zh", "fr"])
    plot.index = ["English", "Arabic", "Chinese", "French"]
    ax = plot.plot.bar(figsize=(8.0, 4.5), rot=0, width=0.8)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set(xlabel="", ylabel="Effective rank: L12 minus L9", title="Effective-rank changes under independent assignments")
    ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.13))
    ax.spines[["top", "right"]].set_visible(False)
    ax.figure.tight_layout()
    (ROOT / "figures").mkdir(exist_ok=True)
    for ext in ("png", "svg"):
        ax.figure.savefig(ROOT / "figures" / f"independent_rank_shifts.{ext}", dpi=300, bbox_inches="tight")
    plt.close(ax.figure)


if __name__ == "__main__":
    main()
