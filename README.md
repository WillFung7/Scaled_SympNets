# Scaled Symplectic Neural Networks

Python Implementation of Scaled Symplectic Neural Networks based on 
Tapley's Ridge Symplectic Neural Networks (R-SympNets, P-SympNets) [1] to 
model dynamical systems in accelerator physics with small-scale coordinates.

## Overview
To model accelerator components or one-turn maps for colliders, a symplectic
surrogate model must be used to ensure trajectories evolve with constant
Hamiltonians. Neural Networks such as SympNets, Hamiltonian Neural Networks,
HenonNets, etc. will get the job done. SympNets work well for problems whose
phase space coordinates are close to unity. However, scaling these coordinates
directly is not possible as the coordinates have to remain symplectic after the
transformation.

Therefore, the repository contains definitions for a scaled Ridge and Polynomial 
scaled SNN. There are three scaling parameters: input scaling, output scaling, and
initial scaling. Input scaling ensures the coordinates get scaled relative to each
other. Output scaling scale the coordinates to unity. Initial Scaling initializes
the scaled SympNet to ensure the gradients don't vanish quickly. 

This repository also contains training, scaling, and analysis helper functions.
This file also contains functions to help calculate the input and output scaling. 
There are also functions for inference calculations, such as calculating rollout
trajectories, and FMA and emittance calculations using batches. An example usage 
of the scaled RSNN functions using a 2D Henon-like (4D Phase Space) Map is also 
included.

## Repository Contents

- `scaled_rsnn.py`: Scaled Ridge SympNet implementation
- `scaled_psnn.py`: Scaled Polynomial SympNet implementation
- `snn_helper.py`: Training, scaling, and analysis utilities
- `BeamBeamSim_calc.py`: FMA and emittance calculation routines
- `Henon_Map_Scaled_RSNN.ipynb`: Henon-like Map example usage

## Status
Code is under development, but is publicly available for use.

## Citations
[1] Tapley, Benjamin K. "Symplectic neural networks based on dynamical systems." arXiv preprint arXiv:2408.09821 (2024).
