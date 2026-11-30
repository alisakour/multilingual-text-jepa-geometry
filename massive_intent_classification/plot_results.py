"""Plot zero-shot CLS accuracy by layer and preprocessing protocol."""
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent


def main():
    data = pd.read_csv(ROOT / "zero_shot_summary.csv")
    data = data[data.pooling.eq("cls") & data.protocol.isin(["raw", "centered"])].copy()
    order = ["infonce_01_e4", "sigreg_01_e4", "xlmr_base", "me5_base"]
    names = ["InfoNCE E4", "SIGReg E4", "XLM-R", "mE5"]
    (ROOT / "figures").mkdir(exist_ok=True)
    for protocol, title in (("raw", "L2 normalization"), ("centered", "English-training centering + L2 normalization")):
        table = data[data.protocol.eq(protocol)].pivot(index="checkpoint", columns="layer", values="accuracy").reindex(order)
        table.index = names
        table.columns = ["L9", "L12"]
        ax = table.plot.bar(figsize=(7.2, 4.3), rot=0, width=0.7)
        ax.set(xlabel="", ylabel="Mean zero-shot accuracy (%)", ylim=(0, 100), title=title)
        ax.legend(frameon=False, loc="upper left")
        ax.spines[["top", "right"]].set_visible(False)
        for bars in ax.containers:
            ax.bar_label(bars, fmt="%.1f", padding=2, fontsize=8)
        ax.figure.tight_layout()
        for ext in ("png", "svg"):
            ax.figure.savefig(ROOT / "figures" / f"cls_accuracy_{protocol}.{ext}", dpi=300, bbox_inches="tight")
        plt.close(ax.figure)


if __name__ == "__main__":
    main()
