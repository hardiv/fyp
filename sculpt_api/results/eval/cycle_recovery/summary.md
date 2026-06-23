# Cycle → recovery / readiness (Phase A — shipped modulation)

The menstrual cycle does **not** enter the per-muscle fatigue EKF (locked #14). It reaches the
recovery axis `R(t)`: `engine/bodystate.py` scales the **sleep-deficit** edge by
`m_phase(c)=1+amp·max(0,sin(2π(c−0.5)))` (peak mid-luteal, **amp=0.15**, a
fixed weak prior from the catalogue — *not* learned/personalised; that is Phase B). Because only
the sleep-deficit edge is modulated, the cycle's effect is **conditional on a sleep deficit**:

| sleep deficit | R follicular | R luteal | luteal drop | drop % | readiness drop |
|---------------|-------------:|---------:|------------:|-------:|---------------:|
| 0 h | 0.858 | 0.858 | 0.000 | 0.0% | 0.000 |
| 1 h | 0.711 | 0.682 | 0.029 | 4.0% | 0.020 |
| 2 h | 0.500 | 0.433 | 0.067 | 13.4% | 0.047 |

At **zero** sleep deficit the luteal phase costs nothing (the modulation has nothing to scale); the same debt costs progressively more recovery in luteal as the deficit grows — the §8 interaction primitive (a *modulation*, not an additive penalty). The amplitude is a fixed weak prior here; **Phase B** makes it a learned, partially-pooled per-user `β_phase` and benchmarks its population-prior → personalised convergence (DESIGN_REFERENCE §7 flagship).
