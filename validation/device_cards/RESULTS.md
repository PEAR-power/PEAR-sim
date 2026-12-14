# Device-card compiler — results on a real datasheet

Device: Infineon IMW120R045M1 (CoolSiC 1200 V, 45 mΩ), datasheet rev. 2.6, 2020-12-11.
Date: 2026-12-03. Capability: `electrothermal.device_card_from_evidence` (experimental).

## How the evidence was produced

Outside PEARSim (not part of this repository): the datasheet figures were digitized.
Figure 21 (Zth) is vector graphics and was read from the PDF path geometry; Figures 7, 8 and
16 are embedded bitmaps and were read by snapping coarse curve guides to dark pixels at
300 dpi. The datasheet and the digitized points are not redistributed here; only the
comparison below is.

Evidence: conduction at Vgs = 15 V, 25 °C (Fig. 7) and 175 °C (Fig. 8), 100 °C as a declared
blend placed by the RDS(on) table (weight 1/3); E_on/E_off vs I_D at 800 V, 175 °C, Rg = 2 Ω
(Fig. 16); single-pulse Zth (Fig. 21), 4 Foster stages.

## Results

| Check | Datasheet | Card | Error | Status |
|---|---:|---:|---:|---|
| v_on 25 °C, 20 A (Table 4, 45 mΩ) | 0.900 V | 0.938 V | +4.2 % | pass |
| v_on 100 °C, 20 A (Table 4, 55 mΩ) | 1.100 V | 1.116 V | +1.5 % | pass |
| v_on 175 °C, 20 A (Table 4, 75 mΩ) | 1.500 V | 1.472 V | −1.9 % | pass |
| E_on 175 °C, 20 A, 800 V (Table 6) | 380 µJ | 379 µJ | −0.2 % | pass |
| E_off 175 °C, 20 A, 800 V (Table 6) | 75 µJ | 88 µJ | +17.1 % | **fail** |
| Rth(j-c) max (Table 3) | 0.66 K/W | 0.659 K/W | −0.1 % | pass |
| Zth vs Foster table printed in Fig. 21 | — | — | max 1.2 % | pass |

Foster fit vs the digitized curve: max 0.9 %, rms 0.4 %. Confidence: conduction `medium`
(raster sources, blend, monotone repairs), thermal `high`, switching `low`, overall `low`.

The E_off failure is the datasheet's own inconsistency, not a resampling error: Figure 16
gives 88 µJ at 20 A / 175 °C, while Table 6 and Figure 15 (E vs Tj at 20 A) both give
74–75 µJ. The compiler reports it and does not choose; a user who trusts the table edits the
evidence.

## Not shown by this result

One device, one vendor, one gate voltage. No diode, IGBT or GaN card was compiled from a
complete datasheet; no comparison with a measured device or a vendor-published loss model.
