# Distance-AF Multimer v1.0.0 on Google Colab

Two notebooks run the unmodified release at tag [v1.0.0](https://github.com/kiharalab/Distance-AFM/tree/v1.0.0) (commit `1d8e6d2`) in Google Colab. This page is the reference for both; the notebooks themselves keep only what you need while running them.

| Notebook | Runtime | What it runs | Open |
|---|---|---|---|
| [Distance_AFM_Colab.ipynb](Distance_AFM_Colab.ipynb) | GPU (T4 or better) | README Step 3 (`main.py`), one refinement per run | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kiharalab/Distance-AFM/blob/main/notebooks/Distance_AFM_Colab.ipynb) |
| [Distance_AFM_Start_Structures_Colab.ipynb](Distance_AFM_Start_Structures_Colab.ipynb) | CPU | README Step 2 (start structures) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kiharalab/Distance-AFM/blob/main/notebooks/Distance_AFM_Start_Structures_Colab.ipynb) |

Contents:

- [What the notebooks run](#what-the-notebooks-run)
- [What you need](#what-you-need)
- [How to run](#how-to-run)
- [Inputs](#inputs)
- [Form fields](#form-fields)
- [Refinement modes](#refinement-modes)
- [Presets, early stopping and coarse tuning](#presets-early-stopping-and-coarse-tuning)
- [Expected runtime](#expected-runtime)
- [Browser disconnects and lost runtimes](#browser-disconnects-and-lost-runtimes)
- [Browser downloads](#browser-downloads)
- [Google Drive](#google-drive)
- [Resume](#resume)
- [Results](#results)
- [The ZIPs](#the-zips)
- [Citation and license](#citation-and-license)

## What the notebooks run

**What Distance-AF Multimer does.** Distance-AF Multimer refines an AlphaFold-Multimer (AFM) model of a protein complex so that it satisfies user-defined Cα–Cα distance restraints. It fine-tunes the AlphaFold structure module on the AFM embedding of the target. The release runs several independent refinements per target: one directly from the AFM model and one per start structure (the chains re-docked to the restraints). Every run contributes one candidate model.

**GPU notebook: one refinement per run.** `Distance_AFM_Colab.ipynb` runs README Step 3 (`main.py`) with the bundled pretrained weights, for **one** refinement: either directly from the AFM model (`refinement = afm_direct`, README Step 3a, no `--start_pdb`) or from **one** start structure that you upload (`refinement = start_structure`, README Step 3b, `--start_pdb`). Colab sessions are limited in length, so each run of the notebook refines a single structure; to get the full candidate set, run it once with `afm_direct` and once per start structure. It does not run Step 1 (the AFM v2.2 embedding needs the multi-terabyte AlphaFold databases), Step 2 or Step 4 (ranking with the external tools FTDMP and LZerD rank sum).

**CPU notebook: start structures (release Step 2).** Start structures need only a CPU and are made in the separate notebook `Distance_AFM_Start_Structures_Colab.ipynb`, on a CPU runtime (or on your own machine with the commands it writes). It runs `train_utils/generate_start_structures.py` with its defaults: it re-docks the chains of your AFM model using the inter-chain distance restraints and writes start structures `<target>_start_0.pdb`, `<target>_start_1.pdb`, ... (the number depends on the target). Choose Runtime → Change runtime type → **CPU**; no GPU is used, even if one is attached.

**From start structures to the candidate set.** The CPU notebook produces a ZIP with `<target>_start_0.pdb`, `<target>_start_1.pdb`, ...; upload one of them to the GPU notebook per run. **Refine each start structure in a separate run** of the GPU notebook: set `refinement = start_structure`, upload one start PDB, and give the `start_chain_mapping` the CPU notebook prints (the generator names the chains A, B, ...). Run the GPU notebook once more with `refinement = afm_direct` for the refinement directly from the AFM model; together these runs give the release's candidate set. Use the same restraints in both notebooks. You can also upload your own template/start structure (README: "If you skip Step 2, pass your own template/start structure's PDB path as `--start_pdb`").

## What you need

**GPU notebook.** The AFM v2.2 `model_1` multimer prediction 0 of your complex: `unrelaxed_model_1_multimer_v2_pred_0.pdb` and the matching `result_model_1_multimer_v2_pred_0.pkl`, both from release Step 1, plus your restraints, and for `start_structure` one start PDB.

**CPU notebook.** The AFM initial model `unrelaxed_model_1_multimer_v2_pred_0.pdb` from release Step 1 (the embedding is not needed here), its chain sequences and your restraints, with at least one inter-chain restraint.

The release example (2N97) is bundled in both notebooks (`use_release_example`, on by default), so you can test them without your own files.

## How to run

**GPU notebook.** Runtime → Change runtime type → **T4 GPU** (or better). Fill in the **Inputs** form, then Runtime → Run all. Cell 4 asks you to upload any input file you did not give as a path. `preset = smoke` only checks that the notebook runs end to end, in about 6–10 minutes on a T4 (estimate), and its models are not usable results; on a free T4, `preset = reduced` gives a short test run. With `save_to_drive`, cell 1 asks for access to Google Drive; stay at the screen until cell 1 has finished.

The cells:

1. Checks the GPU runtime (and the tested Python 3.13 / PyTorch 2.14.1+cu130 runtime, 2026-12) and, with `save_to_drive`, mounts Google Drive.
2. Downloads the release v1.0.0 and installs only the missing dependencies, with the versions the notebook was tested with. Colab already provides PyTorch, NumPy, SciPy, JAX, pandas, einops, dm-tree and tqdm, which are reused as installed. Re-running this cell skips installed modules; a new Colab session starts from a clean disk.
3. Verifies the pretrained weights (`model_dir/multimer/model_state_dict.pt`, shipped in the repository) against a SHA-256 computed from the file at commit `1d8e6d2`; the release publishes no checksum.
4. Validates the inputs (uploading any that were not given as paths) and writes the release input files.
5. Runs the refinement and saves the ZIPs (see [The ZIPs](#the-zips)).
6. Shows the candidate, the restraint satisfaction and a 3D view, and saves `_final.zip`.

**CPU notebook.** Runtime → Change runtime type → **CPU**. Fill in the **Inputs** form, then Runtime → Run all; cell 3 asks you to upload any input file you did not give as a path. Cell 4 runs the generator, saves the ZIP and requests its browser download, and prints what to enter in the GPU notebook.

## Inputs

### Structure and embedding (GPU notebook)

Distance-AF Multimer refines the AFM model with the AFM single and pair representations of the same prediction, so it needs the `result_model_1_multimer_v2_pred_0.pkl` written by release Step 1 (AlphaFold-Multimer v2.2 with full databases) together with the matching `unrelaxed_model_1_multimer_v2_pred_0.pdb`, both unchanged.

- The notebook compares the predicted Cα coordinates stored in the pkl (`structure_module/final_atom_positions`) with the PDB to check that both come from the same prediction in the same residue order, and rejects a pkl without them (the release reads the representations by position).
- `.npz` embeddings are not accepted: an `.npz` carries no record of how its `single` and `pair` rows were ordered, and coordinates added to it by hand cannot prove that order.
- File suffixes are case-sensitive in the release: use `.pkl` and `.pdb`.
- The release does not support ColabFold/MMseqs2 features, and this notebook cannot generate the embedding.
- Only upload pickle files you trust: Python pickle files can run code when loaded.
- The bundled 2N97 example pkl stores only the representations; the notebook accepts it without the coordinate check because it comes from the verified release checkout.
- Large embeddings (the pair array alone is 512·L² bytes) upload slowly through the browser; you can copy them to the VM another way (for example from Google Drive) and give `embedding_path`.

### PDB files (both notebooks)

The PDB files must contain ATOM records only (no HETATM), with chain IDs A–Z, one conformation, and residues numbered 1, 2, 3, ... in each chain, as AlphaFold-Multimer writes them. In the CPU notebook, the initial model is the AFM `unrelaxed_model_1_multimer_v2_pred_0.pdb` of your complex, unchanged; use the same file as `initial_pdb` in the GPU notebook.

### Sequences

Enter one sequence per chain, separated by `:`, in the chain order of the PDB file, for example `SEQUENCEOFCHAIN1:SEQUENCEOFCHAIN2`. They are checked against the PDB to catch a wrong file.

### Restraints

One restraint per row; separate rows with `;` or line breaks. Distances are Cα–Cα in Å.

* Chain format: `chain1,residue1,chain2,residue2,distance`, for example `B,21,C,50,10.04` (two rows: `B,21,C,50,10.04; B,51,C,19,9.63`). **The residue is its position within the chain, counted from 1**, which equals the residue number in the AFM PDB (AFM numbers each chain from 1; the notebook checks this).
* Release format (as in the release `dist_constraint.txt`): `i,j,distance`, where residues are numbered from 1 consecutively over all chains in PDB order. For chains B (98 residues) then C, `B,21,C,50,10.04` is `21,148,10.04`.
* With `distance_mode = bounds`, give a lower and an upper bound instead of the distance: `B,21,C,50,8,12` or `21,148,8,12`; use `-inf`/`inf` for an open bound. This runs the release with `--dist_range=1`.
* Either residue may come first: the notebook writes every restraint with the lower release index first, because the release start-structure generator needs that order.
* Restraints may be inter- or intra-chain (as in the release).
* CPU notebook: the release generator reads point distances only (`i,j,distance`) and needs at least one inter-chain restraint. Distance bounds can be used in the GPU notebook, but not here.

### Domain windows (GPU notebook)

The notebook writes the release `window.txt` with one window per chain (`first,last` residue, numbered from 1 over all chains, inclusive), as the README describes. Known v1.0.0 behaviour, kept unchanged here: `Dataset/dataset.py` marks the rows and columns `first-1` to `last+1` (0-based, end exclusive), so each window also includes the first residue of the next chain. For chains of 87 and 25 residues, the cross-chain pair (87, 88) is treated as within a domain by the losses that use the window. The notebook and the command line give the same result.

## Form fields

The fields shown in the form of both notebooks:

| Field | Default | Meaning |
|---|---|---|
| `use_release_example` | on | Use the bundled 2N97 example; turn it off to use your own inputs (and, in the GPU notebook, for bounds). |
| `target_name` | `my_complex` | Name of your target: an ASCII letter or digit first, then letters, digits, `.`, `_` and `-`, at most 64 characters in all. |
| `sequences` | empty | One sequence per chain, in PDB chain order, separated by `:` (see [Sequences](#sequences)). |
| `restraints_text` | empty | Restraint rows (see [Restraints](#restraints)). Set either this or `restraints_path`, not both; leave both empty to upload a file. |

GPU notebook only:

| Field | Default | Meaning |
|---|---|---|
| `distance_mode` | `point` | `point` distances, or `bounds` (lower and upper bound per row, `--dist_range=1`). |
| `refinement` | `afm_direct` | `afm_direct` refines the AFM model itself (README Step 3a); `start_structure` refines from one uploaded start PDB (Step 3b); `resume` continues an interrupted run from its last `..._epoch<e>.zip` (see [Resume](#resume)). |
| `start_chain_mapping` | empty | Only if the start PDB's chain IDs or chain order differ from the AFM model, as start chain to AFM chain pairs, for example `A:B, B:C`, or `B:B, C:C` to reorder the same IDs (see [Start chain mapping](#start-chain-mapping)). |
| `preset` | `release` | `release`, `reduced` or `smoke` (see [Presets](#presets-early-stopping-and-coarse-tuning)). `smoke` only checks that the notebook runs end to end (about 6–10 min on a T4, estimate); its models are not usable results. |
| `seed` | 999 | `--seed` (999 is the release default). |
| `point_tolerance_angstrom` | 1.0 | With `point` distances, a restraint counts as satisfied in the results if \|model − target\| ≤ this many Å. |
| `save_to_drive` | off | Also copy each ZIP to Google Drive; cell 1 asks for access, and a copy counts only once the notebook reports it as verified. Recommended for `release` runs (see [Google Drive](#google-drive)). |

Fields that are not in the form: double-click the Inputs form (or use the cell's "Show code") to edit them in the code.

| Field | Default | Meaning |
|---|---|---|
| `initial_pdb_path`, `embedding_path`, `restraints_path` | empty | Paths on the VM; in Colab, leave them empty to upload the files when the validation cell runs. Set either `restraints_path` or `restraints_text`, not both; giving both stops the validation cell with an error. The CPU notebook has `initial_pdb_path` and `restraints_path` only. |
| `start_pdb_path` | empty | GPU notebook: one start structure PDB per run (`refinement = start_structure`, or resume of such a run). |
| `resume_zip_path` | empty | GPU notebook, `refinement = resume`: the last `..._epoch<e>.zip` of the interrupted run. |
| `output_root` | empty | Default: `/content/distance-afm` in Colab, `./distance-afm` elsewhere. |
| `gpu_memory_cap_gib` | 0.0 | GPU notebook: caps PyTorch GPU memory per run in GiB (emulates a 16 GB T4); 0 disables the cap. |
| `drive_mount_point` | `/content/drive` | GPU notebook: where cell 1 mounts Google Drive when `save_to_drive` is on. |

The defaults (`preset = release`, `refinement = afm_direct`, `distance_mode = point`, `save_to_drive` off) need no interaction beyond Run all; `save_to_drive` is off by default for that reason.

## Refinement modes

### `afm_direct` and `start_structure`

`afm_direct` refines the AFM model itself: release Step 3a, `main.py` without `--start_pdb`, so the run fits the restraints from the start with no coarse tuning and no rejection check (`--coarse_tuning_epochs` still sets its loss-window boundary and early-stopping gate; see [Presets](#presets-early-stopping-and-coarse-tuning)).

`start_structure` refines from one start PDB: release Step 3b, `--start_pdb=<your file>` with the AFM model kept as `--initial_pdb`; the first `--coarse_tuning_epochs` epochs (coarse tuning, in `start_structure` runs only) pull the model towards the start structure, and the release rejects the run if its loss is still 100 or more at the last of them.

Give exactly one start PDB per run (`start_pdb_path`, or one file in the upload dialog); the notebook refuses more than one, because a run with several start structures would not fit in a Colab session. Make the start structures with the separate CPU notebook `Distance_AFM_Start_Structures_Colab.ipynb` (release Step 2), or use your own.

### Start chain mapping

A start PDB must have the chain IDs of the AFM model in the same order, with the same sequences: the release pairs the chains of the start structure and the AFM model by position, so two chains with the same sequence in swapped order would silently be paired wrongly. If your start PDB names or orders the chains differently (for example, PDBs written by the release generator name the chains A, B, ...; the start-structure notebook prints the mapping to use), give `start_chain_mapping` as `start chain:AFM chain` pairs covering every chain once, for example `A:B, B:C` (or `B:B, C:C` if only the order differs). The notebook then writes a copy with the chains renamed and put in the AFM order, and refines that copy.

## Presets, early stopping and coarse tuning

All presets call the release `main.py` with the release arguments: `--config_preset=model_1_multimer_v3 --dist_weight=0.5 --loose_dist=1 --device_id=0 --seed=<seed>` (999 is the release default). Only these settings differ:

| Setting | `release` (README Step 3) | `reduced` (short test) | `smoke` (notebook check only) |
|---|---|---|---|
| `--epochs` | 20000 | 1000 | 200 |
| `--coarse_tuning_epochs` | 3000 | 500 | 100 |
| `--val_epochs` (intermediate model every N epochs) | 1000 | 500 | 100 |

### The smoke preset

**`smoke` only checks that the notebook runs end to end; its models are not usable results.** It is far too short to refine a structure. On the successful path it runs the same steps as a full run, on a shorter schedule: the input checks; for `start_structure` only, the release's coarse tuning (100 epochs) and its rejection check at the last coarse-tuning epoch; for `afm_direct`, the loss-window boundary at epoch 100; two intermediate models (epochs 100 and 200) with their epoch ZIPs, the release's best-model selection, the run and final ZIPs, and with `save_to_drive` the Drive copies. It cannot reach early stopping (neither can `reduced`), and it does not show whether a `release` run fits in a Colab session.

### Early stopping

Training stops early once the 10-epoch moving-average loss has not improved by more than 0.1% for 1000 epochs, checked only after `--coarse_tuning_epochs`. With `release`, an `afm_direct` run therefore lasts 3001 to 20000 epochs and a `start_structure` run (whose counter restarts after coarse tuning) about 4010 to 20000. A `reduced` or `smoke` run cannot reach 1000 epochs without improvement, so it lasts exactly its `--epochs` unless it is a start-structure run rejected at the end of coarse tuning (below).

### Coarse tuning and `--coarse_tuning_epochs`

`--coarse_tuning_epochs` (C) is passed to every run (the release README's `afm_direct` command omits it, which gives the same default, 3000). Coarse tuning and its rejection check happen only in `start_structure` runs. In an `afm_direct` run C is the loss-window boundary and the early-stopping gate: after epoch C the release computes its 10-epoch moving average only from the losses after C, so the best model at epochs C+1 to C+9 is selected by the loss of single epochs, and early stopping is allowed only after epoch C. A start-structure run whose loss is still 100 or more at the end of coarse tuning is stopped by the release code; the notebook reports it as rejected, with no refined model.

## Expected runtime

**GPU notebook.** One run of this notebook is one refinement. Measured on a lab Quadro RTX 8000 (Turing, like the T4) with PyTorch capped at 14 GiB to emulate a 16 GB T4. The T4 and A100 columns are **estimates, not measurements** (1.0–1.6× and 0.8–1.0× the RTX 8000 time): a refinement epoch is dominated by per-epoch CPU data preparation (the GPU was about 10% busy), so the time depends more on the host CPU than on the GPU. Cells 1–4 add a few minutes.

| Target (residues) | Preset | One run | RTX 8000, measured | Colab T4, estimate | Colab A100, estimate |
|---|---|---|---|---|---|
| 1SB0 (87 + 25) | `reduced` | `afm_direct`, 1000 epochs | 16 min | 16–26 min | 13–16 min |
| 1SB0 (87 + 25) | `reduced` | `start_structure`, 1000 epochs | 18 min | 18–29 min | 15–18 min |
| 2N97 example (98 + 98) | `reduced` | either, 1000 epochs | about 18 min (35 min for both) | 18–28 min | 14–18 min |
| 1SB0 (87 + 25) | `smoke` (notebook check only, no usable models) | `afm_direct`, 200 epochs | 3.8 min (release command line, no memory cap, no epoch ZIPs) | 4–8 min (one Colab Pro T4 run: 5.1 min refinement) | 3–5 min |
| 1SB0 (87 + 25) | `release` | `afm_direct`, all 20000 epochs (no early stop) | 4.5 h (0.80 s/epoch) | 4.5–7.1 h | 3.6–4.5 h |
| any of similar size | `release` | `afm_direct`, 3001–20000 epochs (early stopping) | 0.7–4.5 h | 0.7–7.1 h | 0.6–4.5 h |
| any of similar size | `release` | `start_structure`, about 4010–20000 epochs (early stopping) | 0.9–4.5 h | 0.9–7.1 h | 0.7–4.5 h |

With `save_to_drive`, copying each epoch ZIP (about 86 MB) to Google Drive adds time that was not measured. Peak GPU memory was below 1.3 GiB (PyTorch) in all tests, so memory is not the limit on a T4; time is. A `release` run can take most of a free Colab session and may be stopped by usage limits; the ZIPs saved every `--val_epochs` epochs keep the intermediate models of a run that is cut short.

**CPU notebook.** On a lab CPU, Step 2 took 25 s for 1SB0 (87 + 25 residues, 3 start structures) and cells 3–4 about one minute; on Colab, installing the missing dependencies in cell 2 adds a few minutes.

## Browser disconnects and lost runtimes

If the browser tab closes or loses the network, the cells keep running on the Colab VM for a while and you can reconnect to the same runtime. If the runtime itself is ended (idle timeout, the session limit of at most 12 hours on the free tier, usage limits, or Runtime → Disconnect and delete runtime), the VM and everything under `/content` are deleted, including models and logs that were not downloaded; the run can then be continued from its last intermediate ZIP with `refinement = resume` (see [Resume](#resume)).

The notebook therefore saves ZIPs while the refinement runs: each time the release writes its intermediate model (every `--val_epochs` epochs, `checkpoint-<epoch>-<epoch>/<target>_pred_epoch<epoch>.pdb`), the notebook writes a ZIP of everything so far under its own name (`..._epoch1000.zip`, `..._epoch2000.zip`, ...); each contains the earlier ones' models, and also that epoch's model and optimizer state (`checkpoint.pth`, about 86 MB), from which the run can be resumed.

**Epoch ZIPs are not downloaded by the browser** (downloads of this size did not arrive in a test on Colab): they stay on the VM under `/content/distance-afm`, where you can download them from the Files panel on the left, and with `save_to_drive` they are also copied to Google Drive. To keep a copy without Drive, download it from the Files panel before the runtime ends.

To resume after the runtime has ended you need the last epoch ZIP: a Google Drive copy that the notebook reported as verified (with `save_to_drive`), or a copy you downloaded from the Files panel before the runtime ended (while the same runtime is still alive, its path under `/content/distance-afm` works too). Use `save_to_drive` for `release` runs, and if the notebook warns that an epoch ZIP's Drive copy failed, download that ZIP from the Files panel before the runtime ends.

## Browser downloads

After the run, cell 5 saves a small ZIP with the best model, and cell 6 the complete `_final.zip`; for each of these two the notebook requests a browser download and prints where the ZIP is on the VM. The CPU notebook requests one browser download per run, of its ZIP.

- The request only asks the browser to fetch the file; the notebook cannot confirm that the download arrives (it does not while the browser is disconnected), and a request that fails is reported as a warning and does not stop the notebook.
- Either way the ZIP stays under `/content/distance-afm` until the runtime ends, and you can download it from the Files panel. If a download does not arrive, take it from the Files panel, or allow the download if the browser asked.
- Chrome may ask whether this site may download multiple files after the first one; if it asks, allow it (it may ask again in a new runtime). Other browsers have similar settings.
- Whether or not a download arrives, the ZIP stays on the VM at the printed path until the runtime ends (Files panel on the left), and a copy is on Google Drive when the notebook reports it as verified.

## Google Drive

Recommended for `release` runs. Tick `save_to_drive` to also copy every ZIP to your Google Drive, in `MyDrive/Distance-AFM/<input folder>_<run folder>/`, as soon as it is written and before any browser download is requested; there it survives the end of the runtime and a disconnected browser. Cell 1 then mounts Drive, and Colab asks you to allow access, so stay at the screen until cell 1 has finished. Drive is mounted in cell 1, before any long step, so that the authorization popup appears while you are at the screen. It is off by default, so that a default run needs no interaction.

Each copy is written under a temporary name and gets its final name only after its size and SHA-256 match the ZIP on the VM; the notebook then tries to delete a copy that does not match (and names its temporary file if it cannot), so a ZIP under its final name on Drive is always complete. The notebook says that a ZIP is on Drive only after its copy was verified. With `save_to_drive`, cell 5 also prints how much this run uploads.

When Drive fails, there are four separate cases:

- Access is not allowed, or Drive cannot be mounted or written: cell 1 stops with an error, and nothing has run.
- The copy of an intermediate `..._epoch<e>.zip` fails: a warning is printed and the refinement goes on; that ZIP is then only on the VM (the next epoch ZIP holds that epoch's model again, but not its `checkpoint.pth`).
- The copy of the run ZIP (`afm_direct` or `start_structure`) fails: cell 5 stops with an error after saving the ZIP on the VM and requesting its browser download; cell 6 then shows no results.
- The copy of `_final.zip` fails: cell 6 stops with an error after showing its tables, saving the ZIP on the VM and requesting its browser download.

## Resume

### How to resume

`refinement = resume` continues a run that was cut short, for example when the Colab runtime ended, from its last intermediate ZIP. Give that `..._epoch<e>.zip` as `resume_zip_path`, or upload it when cell 4 asks. The epoch ZIPs are not downloaded automatically, so it comes from Google Drive (its path under `/content/drive/MyDrive/Distance-AFM/`, if `save_to_drive` was on and the notebook reported that copy as verified), from the VM if the same runtime is still alive (its path under `/content/distance-afm`), or from a copy you downloaded from the Files panel; after the runtime has ended without a verified Drive copy and without such a download, the run cannot be resumed.

Give the same inputs, `preset`, `seed` and `distance_mode` as in the interrupted run, and for a `start_structure` run the same start PDB and `start_chain_mapping`; the refinement mode itself is read from the ZIP. A resumed run needs at least 10 epochs left before `--epochs`.

The notebook runs the release with the same arguments plus `--model_dir=<the checkpoint-<e>-<e> directory from the ZIP>`: `Train/train.py` loads the model and optimizer state saved at epoch e and continues with epochs e+1 to `--epochs`, writing to a new run folder. The resumed run's ZIPs contain only the epochs after e; keep the earlier ZIPs for the models before e.

### What the notebook checks

- Every ZIP carries a manifest (`distance_afm_manifest.json`) with the preset and its epoch settings, the seed, the refinement mode and the SHA-256 of every input file the release reads, including the pretrained weights; the notebook refuses to resume if any of them differs from the current inputs and settings.
- It also refuses a ZIP that does not hold exactly one manifest and one `checkpoint.pth`, in the `checkpoint-<e>-<e>` folder the manifest names (in the folder of the refinement mode it records and of the current target), with e a checkpoint epoch of the preset, the manifest's byte count and SHA-256, and e as the epoch stored in the checkpoint (read on the CPU with `torch.load(..., weights_only=True)`) before anything is run.
- Right before the launch, cell 5 hashes the extracted checkpoint, the staged inputs and the pretrained weights again and does not launch if any of them changed after it was checked.
- If the release then does not continue with epoch e+1 (for example, it cannot load the optimizer state, warns and starts again at epoch 1), the notebook stops the run with an error; it reads the first epoch from the new run's `loss_log.txt`, and reports or exports nothing until that file confirms epoch e+1.

### How a resumed run differs from an uninterrupted one

A resumed run is not the same as an uninterrupted one (release v1.0.0 behaviour, kept unchanged here).

- `main.py` seeds the random number generators again from `--seed` when the resumed run starts (the release saves the CPU generator state in `checkpoint.pth` but does not restore it, and does not save the GPU one), so the dropout draws from epoch e+1 on differ from those of the uninterrupted run.
- The data order does not change: a run of this notebook has a single training example (`targets.txt` has one line), and shuffling one example leaves it as it is.
- The release also starts its loss history, best loss and early-stopping count again. **The resumed run's final candidate (`best_checkpoint`) is chosen only from epochs e+10 to the end of the resumed run**, by the release rule in [Results](#results), and the best model of the interrupted run (before epoch e) is not considered: it is not in the intermediate ZIPs, because the release rewrites it in place.
- After epoch `--coarse_tuning_epochs` (C), the release takes the fine-tuning losses from position C of its loss history; the history restarts at the resume, so in a resumed run they begin at epoch e+C+1 instead of C+1. When e is at or after C (as for a `release` run resumed after epoch 3000), this affects both the selection of the best model and early stopping: from epoch e+10 to e+C+9 the best model is selected by the loss of single epochs instead of the 10-epoch moving average, and no epoch counts toward early stopping; the moving average over the fine-tuning losses starts at epoch e+C+10 and the first count at e+C+11, so with the release's patience of 1000 epochs the run cannot stop early before epoch e+C+1010.
- For example, a `release` run resumed at epoch 5000 selects by single-epoch loss from epoch 5010 to 8009 and cannot stop early before epoch 9010; a `smoke` run resumed at epoch 100 selects by single-epoch loss in all its remaining epochs. In an uninterrupted run (e = 0) the same rule selects epochs C+1 to C+9 by single-epoch loss, in `afm_direct` runs too.

## Results

The run contributes one candidate: its `best_checkpoint/<target>_best_pred.pdb`, the model with the lowest 10-epoch moving-average training loss in that run (`best_loss`; during the first 9 epochs after `--coarse_tuning_epochs` the release uses the loss of the single epoch instead of the average; this is how the release selects the model within a run, reported in `best_results.txt` together with the RMSD to the initial AFM model). For a resumed run, see [Resume](#how-a-resumed-run-differs-from-an-uninterrupted-one): the candidate comes only from the epochs after the resume.

The release's candidate set for a target is the `afm_direct` run plus one run per start structure, so run this notebook once for each and collect the candidates from their ZIPs. **Distance-AF Multimer v1.0.0 has no built-in score for ranking candidates across runs.** The paper ranks the candidate set with FTDMP and LZerD rank sum (release Step 4), which this notebook does not run; `best_loss` values from different runs are not a ranking.

Cell 6 shows the candidate with its restraint satisfaction (with `point` distances a restraint is satisfied if \|model − target\| ≤ `point_tolerance_angstrom`; with `bounds` if lower ≤ model distance ≤ upper), the per-restraint table, a 3D view (chains coloured; restraints green = satisfied, red = violated), the wall time per phase and the peak PyTorch GPU memory.

## The ZIPs

**Names and when they are written.** All are saved in `/content/distance-afm` and named `<input folder>_<run folder>_<label>.zip`.

- During the run, cell 5 saves one with the label `epoch<e>` (kept on the VM and, with `save_to_drive`, on Drive; not downloaded by the browser) each time the release writes an intermediate model (every `--val_epochs` epochs): it holds the inputs, the log so far, every intermediate model so far (`checkpoint-<e>-<e>/<target>_pred_epoch<e>.pdb` and `rmsd.txt`) and the model and optimizer state of epoch e (`checkpoint-<e>-<e>/checkpoint.pth`, about 86 MB, needed to resume), but not `best_checkpoint`, which the release rewrites in place during the run.
- When the run ends, cell 5 saves one labelled `afm_direct` or `start_structure` with the best model, and cell 6 saves `_final.zip` (`_final_2.zip` and so on if you run it again).
- Each ZIP is completed before it is published and is never rewritten, so a download still in progress is not affected by the next one; each ZIP contains everything the earlier ones do except their `checkpoint.pth`.

**Drive and downloads.** With `save_to_drive` on, each ZIP is also copied to `MyDrive/Distance-AFM/<input folder>_<run folder>/` right after it is written (for the run and final ZIPs, before their browser download is requested); the copy gets its final name only after its size and SHA-256 match; otherwise the notebook tries to delete it and names the temporary file if it cannot. A failed copy of an intermediate ZIP is reported as a warning and the refinement goes on, while a failed copy of the run or final ZIP stops the cell with an error after the ZIP is saved on the VM and its download requested. For the run and final ZIPs the notebook requests a browser download and prints the ZIP's path on the VM (and on Drive once its copy is verified); see [Browser downloads](#browser-downloads).

**Contents of the final ZIP.**

- your browser uploads except the embedding;
- the release inputs (`release_inputs/`: `targets.txt`, `dist_constraint.txt`, `window.txt` written by the notebook, and the copies of the initial PDB and of the start PDB, renamed if you gave `start_chain_mapping`, that cell 4 checked and the release read);
- the run's log, `best_checkpoint/<target>_best_pred.pdb`, `best_results.txt` and the models saved every `--val_epochs`;
- `commands.sh` (the equivalent release command, with paths on the Colab VM);
- the candidate, restraint and timing tables;
- `distance_afm_manifest.json` (preset, epoch settings, seed, refinement mode, SHA-256 of each input file).

It does not contain the embedding or the model/optimizer checkpoints (about 170 MB per checkpoint). To rerun, supply the embedding again.

**CPU notebook ZIP.** A ZIP with the start structures, the release input file `dist_constraint.txt` written from your restraints, the generator log, and `commands.sh` with the equivalent commands to run Step 2 on your own machine instead (README "Installation" and "Step 2").

**Privacy.** The ZIP contains your structures, restraints and logs; keep that in mind before sharing it.

## Citation and license

**Citation** (from the project README):
Kai Ling, Yuanyuan Zhang, Zicong Zhang, Tsukasa Nakamura, and Daisuke Kihara. Distance-AF Multimer: A Multi-Step Approach for Protein Complex Structure Modeling with User-Defined Distance Constraints. *bioRxiv* (2026). https://doi.org/10.64898/2026.10.14.759232

**Repository:** https://github.com/kiharalab/Distance-AFM. **License:** GNU General Public License v3 ([LICENSE](https://github.com/kiharalab/Distance-AFM/blob/v1.0.0/LICENSE)); the notebooks are distributed under the same license.
