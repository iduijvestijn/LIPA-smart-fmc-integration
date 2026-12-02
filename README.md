# LIPA-smart-fmc-integration

Repository for the MSc thesis on Laser Ultrasonic "smart" FMC acquisition.

## Set up the Python environment

From the repository root, install the project dependencies and install the
project in editable mode using the same interpreter selected for scripts and
Jupyter notebooks:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -e .
```

Editable installation makes the packages under `src` importable regardless of
the current working directory. Use their package names without the `src`
prefix, for example:

```python
from data_io import load_lipa_data
from instruments.m2p5943_daq import SpectrumDAQ
from instruments.thorlabs_kdc101 import KDC101
```

The `src` directory is the source root, not the package namespace. Although
`src.some_package` may work when running from the repository root, use the
package-name imports above consistently.

## Repository Structure

* `src/instruments/`: Hardware drivers for Spectrum AWG (`m2p6576_awg.py`), Spectrum DAQ (`m2p5943_daq.py`), and Thorlabs KDC101 linear stages (`thorlabs_kdc101.py`).
* `src/routines/`: Active acquisition pipeline (`scanning_auto3.py`) and stage utility (`sweep_stage.py`), with archived versions in `routines/legacy/` and prototypes in `routines/experimental/`. See `VERSIONS.md` for schema and unit conventions.
* `src/data_io/`: SI-standardized LIPA-IO HDF5 loader, non-destructive CSPM converter, and dataset concatenation utilities.
* `src/processing/`: Hardware-independent signal processing (filtering, wave arrival fitting, SAW thresholding, spectral analysis, directivity, visualization).
* `src/testing/`: Exploratory analysis and plotting scripts.
