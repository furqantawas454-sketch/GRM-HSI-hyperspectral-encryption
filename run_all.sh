#!/bin/bash
set -e
for s in 00_quick_check 01_phase 02_fixed_points 03_bifurcation 04_lyapunov 05_complexity 06_keydomain 07_statistics 08_differential_key 09_robustness 10_leakage 11_attacks 12_speed 13_spectral 14_prelim; do
  echo "== $s"; python3 $s.py
done
