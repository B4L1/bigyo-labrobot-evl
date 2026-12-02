"""A szerep: A5 ábra – α- és W-vizsgálat, boxplotok a végső költségről méretenként."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from . import stats_b as sb

GROUPS = {"alpha_sweep": ["evl_a0.05", "evl", "evl_a0.5"],
          "memory_sweep": ["evl_W25", "evl", "evl_W75"]}
TITLES = {"alpha_sweep": "α vizsgálat (W = 50%)", "memory_sweep": "Memória (W) vizsgálat (α = 0,2)"}


def sweep_figure(data, path=None):
    """2 sor (α, W) × méretenként 1 oszlop; a medián = vonal, a doboz = IQR. Költség: kisebb = jobb."""
    insts = sorted(data["instances"], key=lambda i: data["instances"][i]["n"])
    fig, axes = plt.subplots(2, len(insts), figsize=(4 * len(insts), 7), squeeze=False)
    for r, (grp, vs) in enumerate(GROUPS.items()):
        for c, iid in enumerate(insts):
            ax = axes[r][c]
            ax.boxplot([sb.finals(data, v, iid) for v in vs], tick_labels=[
                data["variants"][v]["label"].replace("EVL ", "") for v in vs])
            opt = sb.target_of(data["instances"][iid])
            ax.axhline(opt, ls="--", c="g", lw=1)
            ax.set_title(f"{TITLES[grp]}\nn = {data['instances'][iid]['n']}", fontsize=9)
            ax.set_ylabel("végső súlyozott késés")
            ax.tick_params(axis="x", labelsize=7)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=120)
    return fig
