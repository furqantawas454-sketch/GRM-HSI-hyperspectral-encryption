# GRM-HSI: spectrum-first encryption of hyperspectral images with the 4D Gauss ring map

Code for the paper *"Encrypted Hyperspectral Images Still Reveal the Land Cover: Attacks on Chaotic Ciphers and a Spectrum-First Cipher Based on a Four-Dimensional Gauss Ring Map"* (Furqan Ahmad).

The repository contains
- `grm.py`: the 4D Gauss ring map (4D-GRM), its orbits, Lyapunov exponents and keystream;
- `cipher.py`: the GRM-HSI cipher for 16-bit hyperspectral cubes (256-bit key, 128-bit nonce);
- `schemes.py`: the rebuilt designs used in the leakage bench (Villasenor et al., selective band encryption, one key matrix shared by all bands);
- numbered scripts that produce every figure and table of the paper.

## Data
Download the four public scenes (MATLAB files) into `data/`, or set the environment variable `HSI_DATA` to their folder:
`Indian_pines_corrected.mat`, `Indian_pines_gt.mat`, `PaviaU.mat`, `PaviaU_gt.mat`, `Salinas_corrected.mat`, `Salinas_gt.mat`, `Pavia.mat`, `Pavia_gt.mat`.
They are available, for example, from the Grupo de Inteligencia Computacional (GIC) hyperspectral page of the University of the Basque Country or from the Hugging Face datasets `danaroth/indian_pines`, `danaroth/pavia` and `danaroth/salinas`.

## Running
```
pip install -r requirements.txt
bash run_all.sh
```
All results go to `figs/`, `tables/` and `nums/`. Scripts can also be run one by one, in this order:

| Script | Paper item |
|---|---|
| `00_quick_check.py` | exact round trip on all scenes; exponents at the default point |
| `01_phase.py` | Fig. 2 (phase portraits) |
| `02_fixed_points.py` | Table 1 (fixed points) |
| `03_bifurcation.py` | Figs. 3-5 (bifurcation diagrams, route to hyperchaos) |
| `04_lyapunov.py` | Figs. 6-8 (Lyapunov exponents, parameter planes) |
| `05_complexity.py` | Table 2 (SampEn, PE, 0-1 test) |
| `06_keydomain.py` | Fig. 9 (exponents at 20,000 keys) |
| `07_statistics.py` | Figs. 11-13, Tables 3 and 5 (views, histograms, entropy, correlation) |
| `08_differential_key.py` | Tables 9 and 10 (key sensitivity, NPCR/UACI) |
| `09_robustness.py` | Table 15, Fig. 15 (errors and data loss) |
| `10_leakage.py` | Tables 13 and 14, Fig. 14 (leakage bench) |
| `11_attacks.py` | Table 12 (chosen-plaintext attack) |
| `12_speed.py` | Table 16 (speed) |
| `13_spectral.py` | Table 7 (SAM and SID) |
| `14_prelim.py` | Fig. 1 (class spectra, band correlation) |

`02_fixed_points.py` takes about six minutes and `10_leakage.py` about three; the others take seconds to a minute on four cores.

## Using the cipher
```python
from common import load_scene
from cipher import encrypt, decrypt
import os
cube, labels = load_scene("PaviaU")
key, nonce = os.urandom(32), os.urandom(16)      # never reuse a nonce with the same key
c = encrypt(cube, key, nonce)
assert (decrypt(c, key, nonce) == cube).all()
```
GRM-HSI gives confidentiality only; add an authentication tag (for example HMAC-SHA-256 over nonce and cipher cube) when integrity is needed.

## License
MIT
