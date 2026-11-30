# HADES

**High-throughput Analysis for the Design of Energetic Systems**

HADES is a Python package for computational studies of energetic materials. Its `hades` command runs selected calculations on molecules supplied as SMILES. The package includes molecular geometry optimisation, vibrational analysis, thermochemistry and molecular property prediction.

<img width="240" alt="HADES logo" src="https://github.com/user-attachments/assets/324c25e5-314d-4eaa-90b7-ac1ea672e600" />

## Installation

The package is named `hades-em` and declares Python 3.9 or later. To install an editable copy from this repository on Linux or macOS, run:

```bash
git clone https://github.com/J-Harle/HADES.git
cd HADES
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
hades --help
```

## Input and working directory

For your own dataset, provide a CSV with a molecule identifier (`CID`) and a SMILES string (`SMILES`). For example, save the following as `molecules.csv`:

```csv
CID,SMILES
ethanol,CCO
acetone,CC(=O)C
```

From the directory containing the CSV, inspect the paths HADES will use:

```bash
hades -i molecules.csv -c 1
```

This prints the resolved paths and reports `No steps selected.` An input path alone does not read or validate the molecules. Use `hades --help` to see the available calculation stages.

## Calculate molecular descriptors

To calculate RDKit descriptors for the ethanol and acetone example above, run:

```bash
cp molecules.csv descriptors.csv
hades -i descriptors.csv -gprop
```

The generic properties stage (`--generic-properties`) writes the results back to `descriptors.csv`. Open that file to see each molecule’s exact molecular weight (`mol_wt`), rotatable bond count (`rotatable_bond_count`) and Kier flexibility index (`phi`). Running the same command again updates the descriptor columns in place.

## Files and CPU settings

| Option | Behaviour |
| --- | --- |
| `-i`, `--input` | Select an existing CSV. When working from this file, calculation stages receive its path and may update it in place. Use a working copy to preserve the original data. |
| `-o`, `--output` | Name the CSV written by molecule generation. Defaults to `hades_out.csv`. When generation is selected, later stages read this file. |
| `-dir`, `--outdir` | Select the directory for structure files. The default is `OPTIMISED_STRUCTURES/HADES/` under the working directory. |
| `-c`, `--cpus` | Set the CPU count for parallel stages that accept it. The default, `-1`, requests all available cores. |

Relative CSV paths resolve from the directory where you launch HADES. For example, `-dir example` resolves to `OPTIMISED_STRUCTURES/example/`, while `-dir .` selects `OPTIMISED_STRUCTURES/` itself. Use the same working directory and structure directory when returning to previously calculated geometries.

## Development plans

- Add calculator and MACE model-size selection for geometry optimisation, frequencies and enthalpies of formation.
- Extend the enthalpy-of-formation workflow beyond isodesmic reactions and expose reaction-class selection through the CLI.

## Credits

The HADES logo was generated with ChatGPT Images 2.0. The software docstrings were generated with ChatGPT 5.6 Sol.
