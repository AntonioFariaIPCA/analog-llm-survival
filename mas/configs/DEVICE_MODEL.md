# Device model

Parameters of the ten technology presets used in the study, read from
`configs/presets/` by `scripts/device_table.py` (do not edit by hand).
The stress and sourced presets of a technology differ only in read noise.
`sigma_prog` is in units of the tile RMS weight; `sigma_read` multiplies
the input norm (see `src/mas/noise/`). Confidence is the authors' rating
of each value: high, medium or low.

Only the sourced read noise comes from a literature survey (paper, Appendix B).
The other parameters are the authors' assumptions, recorded in the preset
files. Each source line below gives the rationale for the value and, where
one exists, the closest published value and how it compares. Values marked
'No published value verified' are the authors' estimates, not measurements.

| Technology | Preset | sigma_prog | sigma_read | cell bits x slices | DAC / ADC bits | rho_stuck | kappa | Drift | Renormalisation |
|---|---|---|---|---|---|---|---|---|---|
| SRAM | `sram` | 0.0 | 0.002 | 8 x 1 | 8 / 8 | 0.0 | 0.0 | none | none |
| SRAM | `sram_src` | 0.0 | 0.00033 | 8 x 1 | 8 / 8 | 0.0 | 0.0 | none | none |
| CMOS | `cmos` | 0.01 | 0.005 | 8 x 1 | 8 / 10 | 0.0 | 0.025 | none | none |
| CMOS | `cmos_src` | 0.01 | 0.00055 | 8 x 1 | 8 / 10 | 0.0 | 0.025 | none | none |
| FeFET | `fefet_v2` | 0.04 | 0.01 | 2 x 4 | 8 / 8 | 0.002 | 0.01 | log-decade, r = 0.004 per decade | every 1024 tokens |
| FeFET | `fefet_v2_src` | 0.04 | 0.00174 | 2 x 4 | 8 / 8 | 0.002 | 0.01 | log-decade, r = 0.004 per decade | every 1024 tokens |
| ReRAM | `reram_v2` | 0.03 | 0.015 | 2 x 4 | 8 / 8 | 0.005 | 0.008 | none | none |
| ReRAM | `reram_v2_src` | 0.03 | 0.00104 | 2 x 4 | 8 / 8 | 0.005 | 0.008 | none | none |
| PCM | `pcm_v2` | 0.05 | 0.02 | 2 x 4 | 8 / 8 | 0.003 | 0.005 | power law, nu = 0.08 +/- 0.01 | every 128 tokens |
| PCM | `pcm_v2_src` | 0.05 | 0.0025 | 2 x 4 | 8 / 8 | 0.003 | 0.005 | power law, nu = 0.08 +/- 0.01 | every 128 tokens |

## Design choices

The quantisation and renormalisation columns are design choices, not device
measurements, and have no source field. Rationale:

- Weights are 8-bit throughout. SRAM and CMOS hold them in one 8-bit cell; the
  non-volatile cells hold 2 bits (4 levels) each, so a weight takes 4 slices.
  Two bits per cell is a conservative level count for multi-level NVM after
  write-verify.
- 8-bit DAC and ADC are a common precision in published CIM macros (e.g. Jia
  et al. 2020; Joshi et al. 2020; Le Gallo et al. 2023), though many macros use
  fewer bits. CMOS uses a 10-bit ADC, also an assumption: its single analog
  8-bit cell has a wider pre-ADC range than a 2-bit slice, so it is given two
  extra bits; its ADC is swept from 8 to 12 bits.
- Renormalisation removes the mean drift-induced gain loss of each tile. PCM
  drifts as a power law and is renormalised every 128 tokens; FeFET loses a
  little per decade of time and is renormalised every 1024 tokens; SRAM, CMOS
  and ReRAM have no drift in the model and are not renormalised. The
  intervals are assumptions chosen so that renormalisation is frequent
  relative to the drift rate; they were not optimised. Renormalisation is
  ideal: it removes the model's exact mean drift of each tile and does not
  correct the per-tile gain error kappa.

## Sources

Source and confidence of each parameter, as recorded in the preset files.

**SRAM**

- sigma_prog: digital storage, by construction (high)
- sigma_read, stress: Stress setting chosen before the literature survey, ordered by technology: the quietest of the technologies, because charge-domain SRAM compute adds the least device noise. Not a measurement; it lies several times above the surveyed value carried by the sourced preset and is used as a stress test (low)
- sigma_read, sourced: Literature survey of measured CIM macros (paper, Appendix B); Jia, Valavi, Tang, Zhang, Verma, IEEE JSSC 55(9) 2609-2621 (2020): charge-domain SRAM-CIM temporal noise 0.37 LSB of 8-b readout -> SNR 35-85 on LLM outputs; digital SRAM-CIM is exact (sigma_read 0: use sram_quiet as the clean control) (medium)
- rho_stuck: digital cells (high)
- kappa: calibrated at test (high)

**CMOS**

- sigma_prog: Assumed 1 % residual mismatch after trim; mismatch scaling follows Pelgrom et al. (IEEE JSSC 1989), value not taken from it (medium)
- sigma_read, stress: Stress setting chosen before the literature survey, ordered by technology: above SRAM, because current-mode analog cells add thermal and flicker noise. Not a measurement; it lies several times above the surveyed value carried by the sourced preset and is used as a stress test (medium)
- sigma_read, sourced: Literature survey of measured CIM macros (paper, Appendix B); Jia et al. IEEE JSSC 2020 by analogy (capacitor-based analog, same physics); Kavishwar & Shanbhag arXiv 2507.09776 (CSNR metric); current-mode CMOS unquantified (low-medium)
- rho_stuck: no NVM cells to stick (high)
- kappa: Assumed per-tile gain spread of 2.5 %, set large so that one technology carries a strong correlated error; not a measurement (medium)

**FeFET**

- sigma_prog: Assumed. Published FeFET arrays report about 3 % of the programmed threshold span (largest measured spread 38 mV on targets 0.3-1.5 V, Soliman et al., Nat. Commun. 2023); expressed in tile-RMS units on LLM weights that is about 3x the base value of 0.04 at a Gaussian crest factor of about 4 (0.03 x 4 = 0.12; at least 2x, 0.75 x 0.12 = 0.09, even if the most significant 2-bit slice spans only three quarters of the range), and more on heavier-tailed tiles, so the setting is optimistic (low)
- sigma_read, stress: Stress setting chosen before the literature survey, ordered by technology: above CMOS, because ferroelectric threshold fluctuation adds read noise. Not a measurement; it lies several times above the surveyed value carried by the sourced preset and is used as a stress test. The FeFET < ReRAM order is the authors' prior; the surveyed values carried by the sourced presets reverse it (FeFET 1.74e-3, ReRAM 1.04e-3) (low)
- sigma_read, sourced: Literature survey of measured CIM macros (paper, Appendix B); No direct measurement: no measured per-access MAC SNR found for FeFET CIM. Soliman et al. Nat. Commun. 14, 6348 (2023) gives programming spread only. Value = log-centre (geometric mean) of the survey's swept range [5.5e-4, 5.5e-3] (SNR 3-30), covered by the fefet_v2_read* dose grid (low)
- rho_stuck: Assumed stuck-at rate. Published write-verify demonstrations leave about 1 % of cells outside tolerance, not all of them stuck (PCM: 0.9 %, Joshi et al., Nat. Commun. 2020; under 1 % on most cores and 1.6 % on the worst, Le Gallo et al., Nat. Electron. 2023; ReRAM: about 1 %, Wan et al., Nature 2022), so the base values of the FeFET, PCM and ReRAM presets (0.2-0.5 %) are optimistic. The ordering FeFET < PCM < ReRAM is the authors' assumption; no measured comparison was found. In the base presets FeFET is set lowest; no FeFET stuck-cell data was found. No published value verified (low)
- kappa: Assumed per-tile gain spread. Rationale: tile gain errors come from ADC references and column-gain mismatch; published chips calibrate gain per core, column or tile (Le Gallo et al., Nat. Electron. 2023; Ambrogio et al., Nature 2023) but report no residual figure. A residual of about 1 % or less is the authors' assumption for the base presets. No published value verified (low)
- drift r: Assumed log-decade retention loss (imprint and charge trapping). Rationale: threshold shifts of a few mV per decade on a programmed threshold span of about 1.2 V (targets 0.3-1.5 V, Soliman et al., Nat. Commun. 2023) would give about 0.25-0.5 % per decade, but no per-decade measurement was found. The model applies one common factor to every weight, so renormalisation divides it out completely; cell-to-cell spread of FeFET retention is not modelled. No published value verified (low)

**ReRAM**

- sigma_prog: Assumed. Published ReRAM arrays report up to about 10 % of the conductance range as post-programming relaxation spread (Wan et al., Nature 2022); expressed in tile-RMS units on LLM weights that is about 13x the base value of 0.03 at a Gaussian crest factor of about 4 (0.10 x 4 = 0.40; at least about 7x, 0.07 x 4 x 0.75 = 0.21, using the average relaxation spread of about 7 % and a most significant slice spanning three quarters of the range), and more on heavier-tailed tiles, so the setting is optimistic (medium)
- sigma_read, stress: Stress setting chosen before the literature survey, ordered by technology: above FeFET, because filamentary cells show random telegraph noise. Not a measurement; it lies several times above the surveyed value carried by the sourced preset and is used as a stress test. The FeFET < ReRAM order is the authors' prior; the surveyed values carried by the sourced presets reverse it (FeFET 1.74e-3, ReRAM 1.04e-3) (medium)
- sigma_read, sourced: Literature survey of measured CIM macros (paper, Appendix B); No direct measurement: per-access macro SNR not reported. Wan et al. Nature 608, 504 (2022) (NeuRRAM, persistent error only); Rao et al. Nature 615, 823 (2023) (denoised device best case). Value = log-centre (geometric mean) of the survey's swept range [3.3e-4, 3.3e-3] (SNR 5-50) (low)
- rho_stuck: Assumed stuck-at rate. Published write-verify demonstrations leave about 1 % of cells outside tolerance, not all of them stuck (PCM: 0.9 %, Joshi et al., Nat. Commun. 2020; under 1 % on most cores and 1.6 % on the worst, Le Gallo et al., Nat. Electron. 2023; ReRAM: about 1 %, Wan et al., Nature 2022), so the base values of the FeFET, PCM and ReRAM presets (0.2-0.5 %) are optimistic. The ordering FeFET < PCM < ReRAM is the authors' assumption; no measured comparison was found. In the base presets ReRAM is set highest, as stuck-at faults are the standard ReRAM defect model. No published value verified (low)
- kappa: Assumed per-tile gain spread. Rationale: tile gain errors come from ADC references and column-gain mismatch; published chips calibrate gain per core, column or tile (Le Gallo et al., Nat. Electron. 2023; Ambrogio et al., Nature 2023) but report no residual figure. A residual of about 1 % or less is the authors' assumption for the base presets. No published value verified (low)

**PCM**

- sigma_prog: Assumed. Published PCM arrays report about 3.8 % of the conductance range (Joshi et al., Nat. Commun. 2020); expressed in tile-RMS units on LLM weights that is about 3x the base value of 0.05 at a Gaussian crest factor of about 4 (0.038 x 4 = 0.152; at least 2x, 0.75 x 0.152 = 0.114, even if the most significant 2-bit slice spans only three quarters of the range), and more on heavier-tailed tiles, so the setting is optimistic (medium)
- sigma_read, stress: Stress setting chosen before the literature survey, ordered by technology: the noisiest of the five, because the amorphous phase has strong 1/f noise. Not a measurement; it lies several times above the surveyed value carried by the sourced preset and is used as a stress test. Growth with conductance decay, sqrt(G0/G) with reference time t0 = 10 s, is the authors' model choice; the AIHWKit PCM model grows read noise only by a logarithmic factor (about 1.3x over the first month) (medium)
- sigma_read, sourced: Literature survey of measured CIM macros (paper, Appendix B); Le Gallo et al. Nat. Electron. 6, 680 (2023) (HERMES residual MVM error, SNR >= 3-4 on Qwen tiles); AIHWKit PCMLikeNoiseModel (Nandakumar et al. ICECS 2019) on Qwen2.5-7B tiles, 9.7 per access; Ambrogio et al. Nature 620, 768 (2023). Survey value 2.5e-3 fresh (SNR 6.6); the sqrt(G0/G) growth is kept, so at 1 month sigma_read is ~1.65x larger (t0 = 10 s; SNR ~4.0 at Qwen2.5-7B's R_p) (medium)
- rho_stuck: Assumed stuck-at rate. Published write-verify demonstrations leave about 1 % of cells outside tolerance, not all of them stuck (PCM: 0.9 %, Joshi et al., Nat. Commun. 2020; under 1 % on most cores and 1.6 % on the worst, Le Gallo et al., Nat. Electron. 2023; ReRAM: about 1 %, Wan et al., Nature 2022), so the base values of the FeFET, PCM and ReRAM presets (0.2-0.5 %) are optimistic. The ordering FeFET < PCM < ReRAM is the authors' assumption; no measured comparison was found. In the base presets PCM is set between FeFET and ReRAM. No published value verified (low)
- kappa: Assumed per-tile gain spread. Rationale: tile gain errors come from ADC references and column-gain mismatch; published chips calibrate gain per core, column or tile (Le Gallo et al., Nat. Electron. 2023; Ambrogio et al., Nature 2023) but report no residual figure. A residual of about 1 % or less is the authors' assumption for the base presets. PCM is set lowest of the three non-volatile technologies in the table (FeFET, ReRAM, PCM), also by assumption; in the simulator, renormalisation corrects only the mean drift and leaves this tile gain unchanged. No published value verified (low)
- drift nu_bar: Assumed 0.08, toward the high end of reported values: 0.04 (Nandakumar et al., J. Appl. Phys. 2018), about 0.06 (Joshi et al., Nat. Commun. 2020), 0.049-0.1 in the AIHWKit PCM model (low)
- drift sigma_nu: Assumed; the AIHWKit PCM model gives 0.008-0.045 depending on conductance (about 0.04 where its mean is 0.08), so 0.01 is optimistic (low)
