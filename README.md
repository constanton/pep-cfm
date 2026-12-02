# Pep-CFM for Peptide Sequences

## Why

This project implements an independent conditional flow matching (I-CFM)
baseline for HLA-conditioned 9-mer peptide generation, based on the GAN-based approach of Pep-Q-GAN
([source code](https://github.com/orcacomputing/pep-q-gan),
[paper](https://www.biorxiv.org/content/10.64898/2026.07.09.736951v1)) [1]. It
includes its own model, tokenizer, data loader, training loop, and inference
code, and does not use or load GBS samples.

Training data and HLA pseudo-sequences are external inputs. In the
[Pep-Q-GAN repository's `data/` folder](https://github.com/orcacomputing/pep-q-gan/tree/main/data),
the training file is `HLA_pos9mers.txt` and the HLA pseudo-sequence file is
`MHC_pseudo_HLA_only.dat`. The optional NetMHCpan
executable is not included.

## Requirements

- Python 3.12 or newer
- PyTorch and the dependencies installed by this project
- A peptide training file and an HLA pseudo-sequence file
- Optionally, an executable NetMHCpan installation for binding evaluation

Install from this directory:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

Run the scripts below from the project directory after installation.

For the seed analysis notebook, install its optional dependencies with
`python -m pip install -e ".[analysis]"`.

The training file is whitespace-delimited with peptide, label, and HLA allele
columns. A header is optional. Only canonical 9-mers are used. The
pseudo-sequence file contains an HLA allele followed by its amino-acid
pseudo-sequence on each line.

## Train

```bash
./scripts/train.sh \
  train_data=../data/HLA_pos9mers.txt \
  pseudo_file=../data/MHC_pseudo_HLA_only.dat \
  epochs=300 batch_size=256 seed=46
```

Training writes an atomically updated `latest.pt` checkpoint and TensorBoard
logs to a timestamped directory under `outputs/`. To run a Hydra multirun:

```bash
./scripts/train.sh \
  train_data=../data/HLA_pos9mers.txt \
  pseudo_file=../data/MHC_pseudo_HLA_only.dat \
  -m seed=46,47,48
```

## Generate

By default, inference generates peptides for every allele in the
pseudo-sequence file. An optional HLA file can restrict the allele list to one
allele per line.

```bash
./scripts/generate.sh \
  checkpoint=outputs/RUN/latest.pt \
  hla_file=/path/to/alleles.txt \
  samples_per_hla=1000
```

Pass `netmhcpan=/path/to/netMHCpan` to additionally calculate binding metrics.
The evaluation code has been tested with NetMHCpan 4.1, available from the
[IEDB MHC I tool downloads](https://tools.iedb.org/mhci/download/).
Inference writes generated peptide-HLA pairs, positional entropy, and—when
requested—NetMHCpan results under its own timestamped `outputs/` directory.
The checkpoint stores its sampling configuration; inference uses those values
unless overridden on the command line.

## Results

Across three training seeds (46, 47, and 48), each checkpoint generated 1,000
peptides for each of 131 HLA alleles. Values are mean ± sample standard
deviation across seeds.

| Metric | Mean ± SD |
| --- | ---: |
| NetMHCpan-predicted strong binders (EL rank < 0.5%) | 98.40 ± 0.17% |
| Unique sequences within each HLA batch | 91.53 ± 0.94% |
| Mean positional Shannon entropy (over 9 positions and 131 alleles) | 1.883 ± 0.034 bits |

For per-seed analysis and plots, see the
[results analysis notebook](notebooks/results_analysis.ipynb).

Uniqueness is measured within each generated HLA batch and does not measure
novelty against the training set. Binding rates are in-silico NetMHCpan 4.1
predictions, not experimental measurements.

## Model outline

The 32-dimensional standard-normal source is lifted into the 180-dimensional
9-position, 20-amino-acid state space by a seeded frozen orthogonal projection.
A residual velocity network conditions on time and an HLA pseudo-sequence
encoder. Training uses independent conditional flow matching (I-CFM) with
straight-line paths; inference integrates the learned velocity with Euler or
explicit midpoint steps.

## HLA-conditioned flow: training and inference

Dotted arrows indicate training-only loss and weight updates.

```mermaid
flowchart LR
  current_state_node["Current state xₜ<br/>180 values (flattened 9 × 20)<br/>(peptide state)"] --> feature_projection_node["Concatenate features + linear projection<br/>180 + 128 + 512 = 820<br/>Linear 820 → 512"]
  feature_projection_node --> residual_blocks_node["3× Residual MLP blocks<br/>LayerNorm → Linear → SiLU → Linear (512)<br/>Add each block's input back"]
  residual_blocks_node --> velocity_output_node["Predicted velocity<br/>LayerNorm + Linear 512 → 180"]

  time_input_node["Time t<br/>Sinusoidal encoding → MLP<br/>128 output features"] --> feature_projection_node
  hla_input_node["HLA tokens h<br/>Embedding + 1D CNN<br/>Mean pool to 512-D"] --> feature_projection_node

  velocity_output_node --> velocity_split_node((vθ))
  velocity_split_node --> ode_solver_node["ODE solver<br/>Start from x₀; advance xₜ with vθ"]
  ode_solver_node --> current_state_node
  ode_solver_node --> decoder_node["Decode at t = 1<br/>Argmax per position<br/>Generated 9-mer"]

  velocity_split_node -.-> training_loss_node["Velocity loss (MSE)<br/>Target: x₁ − x₀<br/>Training only"]
  training_loss_node -.-> weight_update_node["Update weights<br/>Backpropagate the loss<br/>Training only"]

  classDef trainingOnly stroke-dasharray: 5 5;
  class training_loss_node,weight_update_node trainingOnly;
```

## Test

```bash
python -m unittest discover -s tests
```

## References

[1] E. S. Engdal et al., "Hybrid quantum-classical de novo design of
MHC-binding peptides," *bioRxiv* preprint, Jul. 10, 2026, doi:
[10.64898/2026.07.09.736951](https://doi.org/10.64898/2026.07.09.736951).
