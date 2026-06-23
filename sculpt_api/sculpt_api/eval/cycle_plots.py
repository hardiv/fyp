"""Phase A figure — cycle → recovery / readiness characterisation (EVAL-ONLY).

Two stacked panels over one menstrual cycle (phase bands shaded): systemic recovery ``R(t)`` and leg
readiness ``R·(1−f_legs)``, each as a family of curves over sleep-deficit levels. Shows the shipped
modulation: flat at zero deficit, a luteal dip that deepens with the deficit (the §8 interaction
primitive). Agg backend; EVAL/DEV-only (matplotlib).
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

from sculpt_api.eval.cycle_recovery import CycleRecoveryResult, F_LEGS  # noqa: E402
from sculpt_api.eval.sleep_personas import PHASES  # noqa: E402

_DEFICIT_COLOURS = {0.0: "#27ae60", 1.0: "#e67e22", 2.0: "#c0392b"}


def _draw_phase_bands(ax) -> None:
    for name, lo, hi, colour in PHASES:
        ax.axvspan(lo, hi, alpha=0.10, color=colour, zorder=0, linewidth=0)
    ax.axvspan(0.5, 1.0, alpha=0.0)  # (luteal half is the right side; bands carry the colour)


def cycle_recovery_figure(result: CycleRecoveryResult, out_path: str) -> str:
    cfs = result.cycle_fractions
    fig, (ax_r, ax_rd) = plt.subplots(2, 1, figsize=(13, 8), sharex=True)
    fig.patch.set_facecolor("#fafafa")

    for ax, by_deficit, ylabel, title in (
        (ax_r, result.r_by_deficit, "Systemic recovery R(t)",
         "Cycle → systemic recovery R(t):  luteal costs more recovery, scaled by the sleep deficit"),
        (ax_rd, result.readiness_by_deficit, f"Leg readiness  R·(1−f_legs), f_legs={F_LEGS}",
         "Cycle → leg readiness (same dip flows through to the demanded-muscle readiness)"),
    ):
        ax.set_facecolor("#fafafa")
        _draw_phase_bands(ax)
        ax.axvline(0.75, color="#8e44ad", linewidth=1.0, linestyle="--", zorder=1)
        for deficit, curve in by_deficit.items():
            colour = _DEFICIT_COLOURS.get(deficit, "#333")
            s = result.suppression[deficit]
            ax.plot(cfs, curve, color=colour, linewidth=2.0, zorder=3,
                    label=f"sleep deficit {deficit:.0f}h  (luteal drop {s['drop_pct']:.1f}%)")
        ax.set_ylabel(ylabel, fontsize=9.5)
        ax.set_title(title, fontsize=10.5, pad=8)
        ax.grid(axis="y", alpha=0.20, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(loc="lower left", fontsize=8, framealpha=0.9)

    ax_r.text(0.75, ax_r.get_ylim()[1], "  mid-luteal\n  (peak modulation)", color="#8e44ad",
              fontsize=7.5, va="top", ha="left")

    ax_rd.set_xlabel("Cycle phase (fraction of cycle)", fontsize=10)
    ax_rd.set_xlim(0.0, 1.0)

    # Phase-band legend strip across the bottom.
    handles = [plt.Rectangle((0, 0), 1, 1, fc=colour, alpha=0.35) for _, _, _, colour in PHASES]
    labels = [name for name, _, _, _ in PHASES]
    ax_rd.legend(handles + ax_rd.get_legend_handles_labels()[0],
                 labels + ax_rd.get_legend_handles_labels()[1],
                 loc="lower left", fontsize=7.5, framealpha=0.9, ncol=2)

    fig.suptitle(
        f"How the menstrual cycle reaches recovery & readiness  "
        f"(shipped modulation amp={result.modulation_amp:.2f}, a fixed weak prior — not learned)",
        fontsize=12, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out_path
