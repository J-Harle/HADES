# HADES

**High-throughput Analysis for the Design of Energetic Systems**

HADES is a Python package for computational studies of energetic materials. Its `hades` command runs selected calculations on molecules supplied as SMILES. The package includes molecular geometry optimisation, vibrational analysis, thermochemistry and molecular property prediction.

<img width="240" alt="HADES logo" src="https://github.com/user-attachments/assets/324c25e5-314d-4eaa-90b7-ac1ea672e600" />

## Installation

The package is named `hades-em` and declares Python 3.9 or later. Install an editable copy on Linux or macOS with the following commands.

```bash
git clone https://github.com/J-Harle/HADES.git
cd HADES
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
hades --help
```

## Input and working directory

For your own dataset, provide a CSV with a molecule identifier (`CID`) and a SMILES string (`SMILES`). Use a unique identifier for each molecule. Save this example as `molecules.csv`.

```csv
CID,SMILES
ethanol,CCO
acetone,CC(=O)C
```

From the directory containing the CSV, inspect the paths HADES will use.

```bash
hades -i molecules.csv -c 1
```

This prints the resolved paths and reports `No steps selected.` An input path alone does not read or validate the molecules. Use `hades --help` to see the available calculation stages.

## Running calculations

HADES runs the selected stages in the order shown below, regardless of the order of the flags. If you omit both `-i` and `-g`, HADES defaults to generating 1,000 molecules.

| Flag | Calculation |
| --- | --- |
| `-g N` | Generate N molecules and write the output CSV. |
| `-opt` | Optimise geometries and write structure and thermochemistry files. |
| `-v` | Calculate vibrations for optimised structures. |
| `-s` | Calculate the impact sensitivity metric from vibrational data. |
| `-ob` | Calculate oxygen balance. |
| `-eof` | Estimate gas-phase enthalpies of formation using balanced reference reactions. |
| `-gprop` | Calculate general molecular properties. |
| `-det` | Estimate detonation velocity and pressure. |

**Work on a copy of your CSV.** Calculation stages can rewrite the input file. The `-o` option controls the generation output and does not redirect updates to an existing input CSV.

### Enthalpy of formation

Optimise the example molecules once, then reuse their thermochemistry files to compare two reaction types. Run all commands from the same working directory and keep the molecule IDs and `-dir` value unchanged.

```bash
cp molecules.csv working.csv
hades -i working.csv -opt -dir example -c 1

cp working.csv isodesmic.csv
hades -i isodesmic.csv -eof -dir example -c 1

cp working.csv hyperhomodesmotic.csv
hades -i hyperhomodesmotic.csv -eof -dir example -c 1 --reaction-type hyperhomodesmotic
```

For each identifier, `-eof` reads the enthalpy from `OPTIMISED_STRUCTURES/example/<CID>/<CID>_thermo.txt`. If the file is missing or the enthalpy cannot be read, HADES skips that molecule.

The `--reaction-type` option selects the features HADES balances on both sides of a reaction. All five options conserve atom counts.

| Value | Additional constraints used by HADES |
| --- | --- |
| `isogyric` | Electron pairs and unpaired electrons. |
| `isodesmic` (default) | Counts of each bond type, including the elements at each end. |
| `homodesmotic` | Isodesmic constraints plus carbon atom environments. |
| `hypohomodesmotic` | Isodesmic constraints plus carbon, nitrogen and oxygen atom environments. |
| `hyperhomodesmotic` | Hypohomodesmotic constraints plus bond types between specific C, N and O environments. |

An atom environment includes hybridisation, attached hydrogen count, formal charge and aromaticity. More restrictive criteria can reduce the number of molecules with a prediction. HADES does not automatically switch to a less restrictive criterion.

Each run updates the same three columns for processed molecules.

| CSV column | Meaning |
| --- | --- |
| `Hf /kJmol-1` | Weighted mean enthalpy of formation in kJ mol⁻¹. |
| `Hf_spread /kJmol-1` | Maximum minus minimum estimate across retained reactions in kJ mol⁻¹. |
| `Hf_reaction_type` | Reaction criterion used for the calculation. |

If no reaction passes the balance and energy filters, the two numerical fields are blank. Skipped rows can retain values from an earlier run, so start each comparison from the same clean CSV.

## Files and CPU settings

| Option | Behaviour |
| --- | --- |
| `-i`, `--input` | Select an existing CSV. When working from this file, calculation stages receive its path and may update it in place. Use a working copy to preserve the original data. |
| `-o`, `--output` | Name the CSV written by molecule generation. Defaults to `hades_out.csv`. When generation is selected, later stages read this file. |
| `-dir`, `--outdir` | Select the directory for structure files. The default is `OPTIMISED_STRUCTURES/HADES/` under the working directory. |
| `-c`, `--cpus` | Set the CPU count for parallel stages that accept it. Optimisation and vibration receive the default `-1` for all available cores. The `-eof` stage uses one worker by default. Specify a positive count such as `-c 4` to request more. |

Relative CSV paths resolve from the directory where you launch HADES. For example, `-dir example` resolves to `OPTIMISED_STRUCTURES/example/`, while `-dir .` selects `OPTIMISED_STRUCTURES/` itself. Use the same working directory and structure directory when returning to previously calculated geometries.

## Development plans

- Add calculator and MACE model-size selection for geometry optimisation, frequencies and enthalpies of formation.

<<<<<<< HEAD
## Licence

HADES is licensed under the [Creative Commons Attribution-NonCommercial 4.0 International Licence (CC BY-NC 4.0)](https://creativecommons.org/licenses/by-nc/4.0/). See [LICENSE](LICENSE) for the full terms.
=======
## Authors and acknowledgements

HADES was developed by Joshua T. Harle under the supervision
of Dr Adam A. L. Michalchuk, School of Chemistry, University
of Birmingham.
>>>>>>> 87600a6 (Update README.md acknowledgement)

## Credits

The HADES logo was generated with ChatGPT Images 2.0. The software docstrings were generated with ChatGPT 5.6 Sol.
