"""OP-4a: Receptor-specific neuromodulation channels (ACh nicotinic and group-I mGluR)."""
from __future__ import annotations

from ..config import ModulationConfig


class NeuromodulatorState:
    """Tracks separate bounded ACh nicotinic and group-I mGluR channels (never collapsed to 1 scalar)."""

    def __init__(self, config: ModulationConfig | None = None) -> None:
        self.cfg = config or ModulationConfig()
        self.ach_nicotinic = float(self.cfg.ach_nicotinic)
        self.mglur_group1 = float(self.cfg.mglur_group1)

    def set_channels(self, ach_nicotinic: float | None = None, mglur_group1: float | None = None) -> None:
        if ach_nicotinic is not None:
            if not (0.0 <= ach_nicotinic <= self.cfg.ach_max):
                raise ValueError(f"ach_nicotinic={ach_nicotinic} outside [0, {self.cfg.ach_max}]")
            self.ach_nicotinic = float(ach_nicotinic)
        if mglur_group1 is not None:
            if not (0.0 <= mglur_group1 <= self.cfg.mglur_max):
                raise ValueError(f"mglur_group1={mglur_group1} outside [0, {self.cfg.mglur_max}]")
            self.mglur_group1 = float(mglur_group1)

    def sst_inhibitory_gain(self) -> float:
        """Cholinergic nicotinic facilitation of Martinotti/SST lateral inhibition (Obermayer et al., 2018)."""
        return 1.0 + self.cfg.ach_sst_gain * self.ach_nicotinic

    def sst_mglur1_bias_pA(self) -> float:
        """Group-I mGluR depolarizing activation of Martinotti/SST interneurons (Kroon et al., 2019)."""
        return self.cfg.mglur_sst_bias_pA * self.mglur_group1
