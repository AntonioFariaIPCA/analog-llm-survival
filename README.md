# Can LLMs Survive Analog In-Memory Computing Without Retraining? — code

Code for the pre-registered simulation study described in the paper
*Can LLMs Survive Analog In-Memory Computing Without Retraining?*
(Faria, Morais, Murray, Vilaça). The simulator maps every linear layer of a
pretrained language model onto analog tiles with device presets (SRAM, CMOS,
FeFET, ReRAM, PCM), a converter periphery (DAC/ADC) and read noise, and scores
the noisy model on held-out GSM8K without retraining.

<p align="center"><a href="docs/index.html"><img src="docs/explainer_preview.svg" alt="LLMs of 2B+ parameters have a sharp read-noise threshold" width="820"></a></p>

**Interactive explainer:** `docs/index.html` walks through the study with animated
charts. Open it locally in a browser, or enable GitHub Pages
(Settings → Pages → Deploy from branch → `main`, folder `/docs`) to publish it at
`https://<user>.github.io/<repo>/`.

## Layout

```
mas/                       simulator and study code
  run_mas.py               entry point (models x presets x chips)
  src/mas/                 simulator: noise, periphery, harness, run loop
  src/instruction_following_eval/   IFEval scorer (Google, Apache-2.0, see its LICENSE)
  configs/presets/         device and converter presets (*_src = literature-sourced read noise)
  configs/DEVICE_MODEL.md  table of the ten technology presets, their sources and confidence
  queue/                   phase drivers, job lists and GPU dispatch used to run the study
  tests/gates/             acceptance gates (pytest) and fixtures
  energy/                  energy probe: operation counts and GPU energy (h6_* = hypothesis H5 in the paper)
  crosscheck/              cross-check against AIHWKIT-Lightning
  env/                     helpers and the frozen environment
docs/                      interactive explainer (GitHub Pages) and README figure
```

## Install

Python 3.11 with PyTorch, Hugging Face `transformers` and a CUDA GPU. The exact
environment of the study runs is frozen in
`mas/env/venv.txt`.

## Run

```
cd mas
python run_mas.py --models qwen35_4b --presets sram_src --seeds 0..2    # three simulated chips
pytest tests/gates                                                     # acceptance gates
```

Model weights are downloaded from the Hugging Face Hub on first use.

## Results and analysis

Run outputs are written to `mas/artifacts/`. .


## Licence

To be chosen by the authors before release (see LICENSE).
