---
name: read-microhh
description: Read, navigate, and understand the MicroHH C++/CUDA source code - find a module, trace an .ini setting to the code that reads it, map CPU vs GPU implementations, or see what the checked-out branch changed. Use when asked to explain, explore, search, or modify MicroHH source (advection, diffusion, thermo, chemistry, deposition, radiation, boundary, source/emissions, GPU kernels), or to answer "where is X implemented" / "what does swX do" in this tree.
---

# Reading the MicroHH source

MicroHH is a C++/CUDA LES/DNS atmospheric model: 252 source files in
`src/` + `include/` — 83 `.cxx`, 52 `.cu`, 104 `.h`, 13 `.cuh`, ~4 MB total.
Small enough to search exhaustively, but laid out so that naive reading goes
wrong — **every physics method exists twice, once for CPU and once for
GPU**, and the file you open first is usually the one your build does not
compile.

Drive it with the navigator instead of opening files blind:

```
.claude/skills/read-microhh/nav.py
```

All paths below are relative to the repo root
(`/capstor/store/cscs/empa/em05/vhess/microhh2606/microhh`).
No build, no dependencies — Python 3 stdlib only, every command returns in
~0.2 s.

`nav.py` finds the repo from its own real location, so it runs from any
working directory, including through the symlink at
`~/.claude/skills/read-microhh`. To point it at a different MicroHH
checkout, set `MICROHH_ROOT=/path/to/microhh`.

## Start here

```bash
python3 .claude/skills/read-microhh/nav.py overview
```

Prints the checked-out branch and how far it diverges from upstream, the
30 `Model<TF>` members with their class names, and the exact order the
timeloop calls them (`src/model.cxx`). That call order is the spine of the
code — read it before anything else.

Verified output on the current checkout: branch `develop_kpp_gpu`,
195 commits / 85 files ahead of `origin/develop`.

## The navigator

| Command | Answers |
|---|---|
| `nav.py overview` | branch, module roster, timeloop order |
| `nav.py module <name>` | one module: files, lifecycle, `.ini` options, factory variants, call sites, branch delta |
| `nav.py pair <name>` | **CPU vs GPU**: which methods the `.cu` overrides |
| `nav.py option <pattern>` | `.ini` setting → file:line that reads it, type, default |
| `nav.py switches [group]` | all 76 `sw*` switches, grouped |
| `nav.py branch [--commits]` | what this branch changed, grouped by module |
| `nav.py sym <Name>` | definition of a class, struct, enum, or method |
| `nav.py find <regex> [--ext .cu] [--in chemistry]` | scoped search over `src/` + `include/` only |
| `nav.py show <file> [start] [count]` | print a file with the 22-line GPL header skipped |

### `module` — the main entry point

```bash
python3 .claude/skills/read-microhh/nav.py module chemistry
```

gives, in one screen: the 5 files, the public lifecycle
(`init` → `create` → `update_time_dependent` → `exec` → `exec_stats` /
`exec_cross`, plus `prepare_device` / `backward_device` / `clear_device`),
the `.ini` options it reads, all 12 `src/model.cxx` call sites, and which
of its files this branch touched.

Accepts a member name (`ib`), a class name (`Immersed_boundary`), or any
file stem (`source_gaussian`, `deposition`).

### `pair` — read the right half of the module

```bash
python3 .claude/skills/read-microhh/nav.py pair advec_2
```

```
  method                         src/advec_2.cxx        src/advec_2.cu     verdict
  exec                           313 #ifndef USECUDA    186 #ifdef USECUDA GPU OVERRIDES
  get_cfl                        282 #ifndef USECUDA    153 #ifdef USECUDA GPU OVERRIDES
  create                         271 -                  -                  shared
```

`GPU OVERRIDES` means the `.cxx` body is compiled **only** when CUDA is
off. Run this before quoting or editing any `exec()`.

### Tracing a setting to the code

```bash
python3 .claude/skills/read-microhh/nav.py option swchemistry
python3 .claude/skills/read-microhh/nav.py module advec   # factory section
```

Every `.ini` setting is read by `input.get_item<T>("group", "item", "", default)`.
The `module` output's *implementations* section resolves a factory switch to
the class it selects, e.g. for `advec`:

```
  swadvec="2i5"          -> Advec_2i5                  :70
  swadvec="4m"           -> Advec_4m                   :84
```

## How the code is organised

- `main/microhh.cxx` picks precision at compile time (`FLOAT_SINGLE` →
  `Model<float>`, else `Model<double>`) and calls
  `init()` → `load_or_save()` → `exec()`.
- `src/model.cxx` owns every module as a `shared_ptr` and drives the
  timeloop. Abstract modules (`advec`, `diff`, `thermo`, `pres`,
  `boundary`, `microphys`, `radiation`, `budget`, `source`) are built by a
  static `factory()` that reads a `sw*` switch.
- Naming: `src/X.cxx` CPU, `src/X.cu` GPU, `include/X.h` interface,
  `include/X_kernels.h` CPU kernels, `include/X_kernels.cuh` GPU kernels
  (13 of these). Header-only kernel files have no `.cxx`.
- Everything is templated on `<TF>` (the float type), so definitions read
  `Chemistry<TF>::exec`, not `Chemistry::exec`.

## Gotchas

These cost real time if you don't know them.

- **The same method is defined twice.** `src/X.cxx` guards its body with
  `#ifndef USECUDA`; `src/X.cu` supplies the same
  `Class<TF>::method` under `#ifdef USECUDA`. Reading only the `.cxx` and
  concluding "this is what `exec` does" is wrong for every GPU build.
  Always `nav.py pair <module>` first.

- **`/usr/bin/grep` is ugrep 7.8.4, not GNU grep.** Any pattern starting
  with `-` is parsed as an option:

  ```
  $ grep -rn "->" src/model.cxx
  ugrep: invalid option ->
  ```

  Worse, it **exits 0**, so the failure is silent in a pipeline. Use
  `grep -e "->"`, or just use `nav.py find`, which scans in Python and
  never touches grep.

- **Member name ≠ file stem.** `ib` is `Immersed_boundary` in
  `immersed_boundary.*`. `lsm` (`Land_surface`) is *only* forward-declared
  in `include/model.h` — it has no `land_surface.cxx` on this branch; the
  land-surface code lives in `boundary_surface_lsm.*` and
  `include/land_surface_kernels{,_gpu}.h`. `nav.py module` resolves all of
  these for you.

- **Commented-out `get_item` calls look live.** `src/chemistry.cxx:58`
  carries a `//`-disabled `swscheme`. Grepping for `get_item` will report
  it as a setting that exists; it does not. `nav.py` strips comments
  quote-aware before matching.

- **Two GPU launch styles coexist.** Older code launches raw
  (`kernel<TF><<<gridGPU, blockGPU>>>(...)`, e.g. `src/advec_2.cu:169`);
  newer code uses `launch_grid_kernel<Namespace::kernel_g<TF>>(...)` with a
  `Grid_layout` from `include/cuda_tiling.h:198` (e.g. `src/advec_2i5.cu`).
  Don't assume one pattern when searching for a kernel launch.

- **Every file opens with the same 22-line GPL header.** `head -30` on a
  source file is almost all licence. Use `nav.py show <file>`, which starts
  at line 23.

- **Don't search the whole tree.** `cases/` (33 cases), `rte-rrtmgp-cpp/`
  (the radiation submodule), and the untracked `build_santis*/` dirs dwarf
  the model source and will bury your hits. `nav.py` scans `src/` and
  `include/` only; reach into `cases/` or `rte-rrtmgp-cpp/` deliberately.

- **`build_santis/microhh` is a symlink** to
  `build_santis_single/microhh` (the single-precision binary). The build
  dirs are untracked; ignore them when reading source.

## Branch-specific reading

This checkout is on a fork (`origin` = `xiaoxingzuo/microhh`), not upstream
microhh. The branch's own upstream is itself, so comparisons must name a
mainline ref — `nav.py` uses `origin/develop` automatically.

```bash
python3 .claude/skills/read-microhh/nav.py branch            # files by module
python3 .claude/skills/read-microhh/nav.py branch --commits  # the 195 commits
```

On `develop_kpp_gpu` the delta is concentrated in **plume chemistry on
GPU** and a **split of the source/emission module**:

- `chemistry` + `deposition`: CPU kernels in
  `include/chemistry_plume_kernels.h` (`namespace Chemistry_plume_kernels`,
  aliased `cpk`), GPU mirror in `include/chemistry_plume_kernels.cuh`
  (`Chemistry_plume_kernels_g`, aliased `cpkg`). `src/chemistry.cxx:114`
  calls `cpk::pss<TF>(...)`; `src/chemistry.cu:60` launches
  `cpkg::pss<TF><<<...>>>`. Keeping those two `pss` bodies in step *is* the
  branch — `HEAD` (`333767bf`) changes the CPU QSSA loop from
  `i_qssa<2` to `i_qssa<15` to match the GPU.
- `source` was split into `source_3d` and `source_gaussian`, each with
  `.cxx` / `.cu` / `_kernels.h` / `_kernels.cuh`.
- New cases: `cases/plume_chem/`, `cases/tata_steel_per/`.

Since this is a fork branch, `nav.py branch` output changes when the branch
does — re-run it rather than trusting the summary above verbatim.

## Worked example

"How is plume chemistry applied on GPU, and what selects it?"

```bash
N=.claude/skills/read-microhh/nav.py
python3 $N option swchemistry          # [chemistry] swchemistry, bool, default=false, src/chemistry.cxx:57
python3 $N module chemistry            # files, lifecycle, 12 call sites in model.cxx
python3 $N pair chemistry              # exec + update_time_dependent are GPU OVERRIDES
python3 $N find "::pss" --in chemistry # cpk::pss (CPU) vs cpkg::pss (GPU)
python3 $N show include/chemistry_plume_kernels.cuh 36 40
```

Five commands, no full-file reads, and you have the whole path from the
`.ini` switch to the CUDA kernel.
