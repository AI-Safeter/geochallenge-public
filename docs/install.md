# Install everything

For the exact spot: Linux or WSL2, Python 3.10-3.12, and an NVIDIA GPU with 8 GB or more (one
matched pair of photos peaks at about 7.9 GB on an RTX 4060). **Without an NVIDIA GPU `locate`
does not search the Street View around its answer**; on a smaller or busy one the search runs on
the CPU and mostly runs out of time. The tools that compare photos then run on the CPU too, much
slower. Environments, model weights and caches stay inside the repository, under `.cache/`.

On WSL with the repository on a Windows drive (`/mnt/c`, `/mnt/d`), write
`GEOCHAL_VENV_HOME=~/geochallenge-venvs` in front of both `bash setup.sh` lines. Python reads
its libraries there through a slow file bridge: importing torch and transformers took 26-83 s,
and about 3 s from the Linux disk, on every tool that loads a model. This builds the environments
on the Linux disk; `.cache/` keeps links to them. (Environments that exist stay where they are.)

```bash
bash setup.sh                 # main environment + unit tests (~6 GB with torch)
bash setup.sh --all --models  # + OCR, country, terrain environments, weights (~12 GB more)
source .cache/env.sh          # in every new terminal, also where the quick start's .venv is active
geochal --help
.cache/venv/bin/python tools/build_clue_tables.py guidebook image_clue   # optional: GeoGuessr tips
```

The two tip tables behind `clue-search` and `country-tips` are not shipped (their
texts quote GeoGuessr guide sites; see `data/clues/SOURCES.md`); without them both
commands return a note instead of tips. No API key is needed for the default sources.
Several runs can [share one GPU](services.md#sharing-one-gpu-between-runs).
