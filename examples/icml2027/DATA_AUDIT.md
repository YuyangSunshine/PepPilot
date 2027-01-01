# ICML application development data audit

This package prepares **six real experimental starting complexes across four target families**. It supplies source-qualified inputs for the `reference_pose_development` computational profile. It does not establish agent performance, candidate affinity, production MD readiness, or a blinded test set. The planned **24 test tasks remain unprepared and unfrozen**.

The audit below was executed against the pinned public files. Its machine-readable result is `data/source_audit.json`. A successful preparation exit means that the specified source and chemical-identity checks passed; it is not a scientific success endpoint for generated peptides.

## Prepared development systems

| Task | Source peptide chain | Receptor chains | Family group | Preserved topology | Ligand heavy atoms | Material status |
| --- | --- | --- | --- | --- | ---: | --- |
| `cycpep-dev-5xn3` | B | A | SPSB2 | Head-to-tail amide | 62 | Source graph and coordinate stereochemistry verified |
| `cycpep-dev-2qki` | G | A | Complement C3 | Acetyl N terminus, amidated C terminus, Cys2–Cys12 disulfide | 113 | Source graph and coordinate stereochemistry verified |
| `cycpep-dev-4gly` | B | A | Urokinase/uPA | Amidated C terminus, Cys1–Cys12 and Cys2–Cys7 disulfides | 98 | Source graph and coordinate stereochemistry verified |
| `cycpep-dev-3av9` | X | A+B | HIV-1 integrase | Head-to-tail amide | 60 | Source graph and coordinate stereochemistry verified |
| `cycpep-dev-3ava` | X | A+B | HIV-1 integrase | Head-to-tail amide | 62 | Source graph and coordinate stereochemistry verified |
| `cycpep-dev-3wne` | C | A+B | HIV-1 integrase | Head-to-tail amide | 44 | Source graph and coordinate stereochemistry verified |

Each task JSON records the complete parent BILN, observed chains, source reference, fixed disulfide positions, and the compiled reference SDF. The six cases are **six development complexes, not six independent targets**. The three integrase complexes belong to one family. Future test selection must exclude these four families and related sequence/structure components, including overlaps found in other databases.

Material readiness is separate from search-backend readiness. The two disulfide cases require a crosslink-aware search path that preserves all anchors. The repository's `single_edit` contract excludes additional links. They must remain blocked for any backend that cannot preserve their topology; converting them into linear peptides or simple head-to-tail rings is not an admissible workaround. `metadata.search_backend_qualified` starts at `false` for all cases. A real backend canary must establish its own qualification evidence.

These are public reference structures already inspected during development. They are not hidden evaluation answers. The previously used two AnewDesignBench tasks are also seen development evidence and must not be relabeled as independent blind tests.

## Sources and inventory

### CycPepBenchmark reference dataset

Source: [novonordisk-research/CycPepBenchmark](https://github.com/novonordisk-research/CycPepBenchmark/tree/3191b55d5db571b207386f5239b168a869ba6dbc), pinned commit `3191b55d5db571b207386f5239b168a869ba6dbc`.

The source README identifies `Dataset/` as reference structures and `Results/` as predictions. Preparation reads **only** `Dataset/data.csv` and the indexed members of `Dataset/pdbs.zip`. It does not use predicted Results structures as observed complexes. The repository has an MIT license, copyright 2025 JVDJ (Jovan Damjanovic); the downloaded source directory retains the original license. PDB links for the selected structures are [5XN3](https://www.rcsb.org/structure/5XN3), [2QKI](https://www.rcsb.org/structure/2QKI), [4GLY](https://www.rcsb.org/structure/4GLY), [3AV9](https://www.rcsb.org/structure/3AV9), [3AVA](https://www.rcsb.org/structure/3AVA), and [3WNE](https://www.rcsb.org/structure/3WNE).

| Quantity | Audited count | Interpretation |
| --- | ---: | --- |
| Index rows | 112 | Includes monomers, repeated representations, and analogs |
| Rows without a target sequence | 45 | Conformation references, not target–lead design tasks |
| Rows with a target sequence | 67 | Still not independent observed complexes |
| Target rows whose own peptide is present in the indexed PDB | 38 | Includes FASTA/SMILES representations of the same pose |
| Target rows without their own observed pose | 29 | Cannot provide experimental starting coordinates for that analog |
| Unique observed PDB/peptide-chain/receptor-chain combinations | 23 | Deduplicated experimental complexes before topology qualification |
| Exact target sequence strings in those observed complexes | 11 | Includes closely related and truncated sequences; not 11 independent families |

This source alone does not provide 6 development plus 24 independent test tasks. No bare `affinity`, `ki`, or `ic50` column is used as a design objective or a candidate label. Endpoint comparability and units would need a separate assay audit before any experimental replay experiment.

The preparation script checks SHA-256 digests of the pinned index, archive, README, and license before reading them. Each selected complex keeps its own source and chemical-validation JSON files. Downloads and derived coordinates stay under ignored `data/raw/` and `data/derived/`; the whole external database is not part of the code change.

### Propedia metadata: candidate pool only

Source: [LBS-UFMG/propedia26-sm](https://github.com/LBS-UFMG/propedia26-sm/tree/89145f31aa752cc18a867b4d7357719bc7f9d751), pinned commit `89145f31aa752cc18a867b4d7357719bc7f9d751`. The local audit checks the exact metadata SHA-256 recorded in `data/sources.json`.

The metadata file contains 73,392 rows. An initial filter for canonical paired peptide/protein sequences, X-ray resolution at most 3.0 Å, peptide length 6–20 residues, and receptor length 51–700 residues retains **13,035 rows**, covering **5,687 PDB IDs**, **6,516 exact receptor sequences**, and **4,526 peptide sequences**. These are metadata candidates, not structure-qualified tasks or independent families.

The columns named predicted binding affinity and predicted dissociation constant are predictions. They are not experimental affinity labels. They are not copied into task objectives or planner inputs. No permission-gated data was downloaded. The pinned supplementary repository has no root license file; this work uses the public metadata locally for audit, records its source, and does not redistribute the full metadata file.

Before selecting any of the planned 24 tests, the remaining work is to establish a family/connected-component split that excludes the development families, fetch the selected public structures, check each peptide's actual chemical identity and terminals, review the relevant receptor assembly, exclude missing or ambiguous chemistry, and freeze the task list before inspecting method outcomes. The existing repository's Propedia split report was not rerun here. A metadata count cannot certify the final number of eligible independent tests.

## Source qualification checks

`prepare_tasks.py` performs the following checks for each selected development row:

1. It requires a target sequence and `included_in_pdb=TRUE`. A related analog's pose cannot serve as an observed pose for the requested peptide.
2. It selects the declared peptide and receptor chains, excludes water and hydrogen atoms, and applies an explicit blank-or-A alternate-location policy. Duplicate atom identities or missing chains block admission.
3. It derives canonical residues and explicit terminal caps from the actual PDB residue records, checks that the observed sequence equals the indexed FASTA, and preserves source SSBOND or supported head-to-tail closure evidence. It rejects unsupported covalent adducts.
4. It compiles the complete BILN through PepPilot at pH 7.4. Where an author SMILES is available, full isomeric identity must agree after **protonation-only normalization using RDKit Uncharger**. Tautomer normalization is not used.
5. It requires the observed ligand's heavy-atom and bond counts to match the compiled graph, assigns bond orders from the template, and then independently reassigns stereochemistry from the experimental coordinates. The resulting isomeric molecular graph must exactly match the compiled parent. It does not drop OXT atoms, delete bonds, or repair missing atoms merely to force identity.
6. It checks omitted nonwater atoms in unselected chains within 4.5 Å of the ligand. Such an omitted environment blocks the simple chain policy pending review.
7. It writes the reference SDF with the observed coordinates and verified chemical graph, preserves PDB atom/residue identity in the audit, and records input file digests. SDF generation headers exclude wall-clock timestamps so regeneration does not change a digest solely because of the run date.

The reference SDF is a pH-7.4 compiled graph mapped onto experimental heavy-atom coordinates. The inferred protonation state is not an experimental measurement. Receptor outputs are selected heavy-atom structures for distance/contact diagnostics; receptor missing-loop completeness, force-field qualification, biological-assembly equivalence, solvent, and production MD admission are not established by this preparation.

### Examples deliberately excluded during source inspection

| Source case | Reason for exclusion from the first six |
| --- | --- |
| 4X1N / 4X1S | FASTA omits a covalently attached MRZ component; interpreting the modified position as plain Ala loses chemistry |
| 4X1Q | The observed terminal atom set does not match the compiled free-terminal graph; no automatic terminal repair is admitted |
| 3ZGC | The indexed receptor chain A omits nearby nonwater chain-B atoms within 4.5 Å of the ligand; assembly/chain-policy review is needed |
| Compstatin analog rows marked `included_in_pdb=FALSE` | The indexed complex supplies a related peptide's pose, not that analog's own observed structure |

These exclusions are not evidence that the structures are biologically invalid. They show that the current narrow preparation contract cannot admit them without additional justified modeling choices.

## Files and path schema

`data/development_selection.json` is the manually reviewed selection and family assignment. `data/development_tasks.json` contains the material inventory, inline task objects, and `task_files` entries. The runner should load the **individual** `data/tasks/cycpep-dev-*.json` files.

All paths in an individual task are relative to that task JSON's containing directory, indicated by `metadata.path_base = "task_json_directory"`. For example, `data/tasks/cycpep-dev-5xn3.json` uses `../derived/cycpepbenchmark/5xn3/receptor.pdb`; it must be resolved against `data/tasks/`, not the shell's working directory. Inline task paths in `data/development_tasks.json` instead use that inventory file's `data/` directory. Moving a task JSON without rebasing its paths is unsupported.

| Field | Meaning | Visibility |
| --- | --- | --- |
| `parent_notation` | Complete source-verified BILN, including caps and covalent links | Planner-visible input |
| `receptor_path` | Selected receptor heavy-atom PDB | Planner-visible input |
| `context.reference_sdf` | Observed ligand coordinates with verified graph | Planner-visible input for the development profile |
| `context.reference_complex_path` | Original indexed complex | Planner-visible source material |
| `context.peptide_chain`, `context.target_chains` | Explicit source chain choices | Planner-visible input |
| `context.evaluation_profile` | `reference_pose_development` | Planner-visible profile |
| `objectives` | `proxy_reward`, maximize, unit `arbitrary_proxy` | Computational proxy only |
| `metadata.family_id`, `metadata.split` | Family and development/test accounting | Bookkeeping; excluded from planner serialization |
| `metadata.chemical_validation_path` | Detailed source graph, stereo, topology, and atom-map checks | Bookkeeping |
| `metadata.input_sha256.receptor_path` | SHA-256 of the receptor file bytes | Preflight integrity check |
| `metadata.input_sha256.reference_sdf` | SHA-256 of the reference SDF bytes | Preflight integrity check |
| `metadata.readiness` | `development_geometry_ready` after this audit | Material readiness only |
| `metadata.search_backend_qualified` | Initially false; backend canary is separate | Execution qualification is not implied |

The required candidate checks are `chemical_identity`, `task_constraints`, `required_modification`, and `conformer_geometry`. A measured affinity target is deliberately absent. Generated candidates have no experimental labels in this package.

For a runner configuration in `examples/icml2027/configs/`, a task entry is:

```json
{"path": "../data/tasks/cycpep-dev-5xn3.json", "family_id": "SPSB2", "split": "development"}
```

## Recreate and validate

From the repository root, using the project's isolated environment:

```bash
.venv/bin/python examples/icml2027/prepare_tasks.py --fetch
```

The `--fetch` option only obtains the four pinned public CycPepBenchmark files if they are absent. It does not download any gated resource and does not fetch model predictions. RDKit and PepPilot must be installed in the active environment.

To include the local Propedia metadata audit:

```bash
.venv/bin/python examples/icml2027/prepare_tasks.py \
  --propedia-csv examples/icml2027/data/raw/propedia26/metadata.csv
```

The Propedia file is optional and is not obtained by `--fetch`. Its pinned public URL and digest are in `data/sources.json`. Both commands rebuild the input-material manifests. They do not run candidate design, docking, molecular dynamics, or an experimental-label replay study. Rebuilding after an experiment begins must be treated as an input change and checked against the run's recorded hashes.

Targeted data-admission regression checks are in `tests/experiments/test_task_audit.py`:

```bash
.venv/bin/python -m pytest tests/experiments/test_task_audit.py -q
```
