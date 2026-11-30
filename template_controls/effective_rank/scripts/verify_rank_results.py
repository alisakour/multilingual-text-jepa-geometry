"""Recompute effective-rank summaries and reproduction checks from archived CSVs."""
from pathlib import Path
from tempfile import TemporaryDirectory
import shutil
import numpy as np
import pandas as pd
import evaluate_template_rank as evaluation

ARCHIVE = Path(__file__).resolve().parents[1] / "results"


def main():
    with TemporaryDirectory() as tmp:
        evaluation.OUT = Path(tmp) / "partition"
        evaluation.OUT.mkdir()
        for name in ("metrics.csv", "infonce_01_e4_rank_metrics.csv", "sigreg_01_e4_rank_metrics.csv"):
            shutil.copy2(ARCHIVE / name, evaluation.OUT / name)
        evaluation.check_and_summarize()
        for name in ("rank_metrics.csv", "rank_summary.csv", "rank_assignment_contrasts.csv",
                     "rank_reproduction.csv", "partition_reproduction.csv"):
            pd.testing.assert_frame_equal(pd.read_csv(evaluation.OUT / name),
                                          pd.read_csv(ARCHIVE / name),
                                          check_exact=False, atol=1e-9, rtol=1e-9)
        rank = pd.read_csv(ARCHIVE / "rank_metrics.csv")
        shifts = rank.pivot(index=["checkpoint", "seed", "condition", "complement", "pooling", "language"],
                            columns="layer", values="effective_rank")
        delta = shifts[12] - shifts[9]
        for (model, pool), values in delta.groupby(level=["checkpoint", "pooling"]):
            assert len(values) == 128
            assert (values > 0).all() if model.startswith("infonce") and pool == "cls" else (values < 0).all()
        assert np.isfinite(rank.effective_rank).all()
        lengths = pd.read_csv(ARCHIVE / "token_length_audit.csv")
        assert lengths.n_over_64.eq(0).all()
    print("Archived effective-rank summaries and checks verified.")


if __name__ == "__main__":
    main()
