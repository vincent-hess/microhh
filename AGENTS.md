# Instructions for coding agents

This is a research branch of MicroHH (a C++/CUDA LES/DNS model). The code is shared with
upstream and with other people's branches, so every change has to stay easy to review and
to merge.

## Keep changes minimal

- Make the smallest diff that does the task.
- Do not refactor, rename, reformat, reorder includes or change whitespace in code you were
  not asked to change. No "while I am here" clean-ups.
- Prefer extending an existing file or function over adding files, classes or abstractions.
  A new file is fine as the `.cu` / `.cuh` twin of an existing CPU file, or when the task
  cannot be done without it.
- Add no external dependencies.
- Do not change the submodules (`rte-rrtmgp-cpp/`, `external/`), `.ini` defaults or the case
  files in `cases/` unless the task asks for it.
- If you find an unrelated bug, report it. Do not fix it in the same change.

## Existing builds must not change

- Guard new code with the existing switches: `USECUDA`, `USEMPI`, `FLOAT_SINGLE`.
- The serial CPU build, the CPU-MPI build and the single-GPU build must give the same
  results as before, unless the task says otherwise.

## CPU and GPU versions belong together

- `src/X.cxx` and `include/X_kernels.h` hold the CPU code, `src/X.cu` and
  `include/X_kernels.cuh` the GPU code. The `.cxx` body of a method is often compiled only
  without CUDA (`#ifndef USECUDA`), and the `.cu` file supplies the same method for the GPU.
- When you change one of the two, make the matching change in the other, or say why it is
  not needed.

## Coding conventions

The rules are in `doc/coding_conventions.cxx`. Read it before writing code. In short:

- Words are separated by underscores.
- Classes, structs, enums, namespaces and typedefs start with an upper-case letter
  (`Thermo_moist`). Functions and variables are lower case (`exec_stats`).
- GPU versions of functions and variables carry the suffix `_g` (`boundary_cyclic_g`).
- Accessors and mutators contain the exact variable name (`get_calc_mean_profs`).
- Functions that refer to a quantity use its exact name (`calc_mask_ql`).
- Indent with four spaces, no tabs. Put a space after `if`, `for`, `while` and `catch`.
- Declare variables in the innermost scope, where they are first needed, and make
  everything `const` that never changes.
- The JSF C++ coding standard is the guideline for everything else.

Also follow what the code already does:

- Classes and kernels are templates on the float type `TF`.
- Every source file starts with the 22-line GPL header. Copy it into new files.
- Match the style of the file you are editing, including its brace and line-break style.

## Finding your way

- `python3 .claude/skills/read-microhh/nav.py overview` prints the modules and the order of
  the time loop. `nav.py pair <module>` shows which methods the GPU file overrides,
  `nav.py module <name>` and `nav.py option <setting>` trace modules and `.ini` settings.
- Search only `src/`, `include/` and `main/`. `cases/`, `rte-rrtmgp-cpp/` and the build
  directories bury the hits.
- The system `grep` is ugrep. A pattern that starts with `-` needs `grep -e`.

## Building and running

- The CSCS Santis settings are in `config/cscs_santis.cmake`. The `build_santis*`
  directories are untracked; do not commit them.
- Never start Slurm jobs (`sbatch`, `srun`, `salloc`) without explicit permission from the
  user.
- Commit only when the user asks.
