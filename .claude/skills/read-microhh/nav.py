#!/usr/bin/env python3
"""
nav.py - source-code navigator for the MicroHH tree.

Answers the questions an agent actually has when reading MicroHH, without
dumping whole files: which files make up a module, what .ini options it
reads, where the timeloop calls it, what this branch changed.

Pure stdlib. Scans src/ + include/ in Python (~4 MB, instant) rather than
shelling out to grep -- /usr/bin/grep on this machine is ugrep, whose option
parsing chokes on patterns starting with '-' (e.g. '->').

Run `nav.py` with no arguments for the command list.
"""

import os
import re
import subprocess
import sys

# Repo root = three levels above .claude/skills/read-microhh/.
# realpath, not abspath: this script is commonly reached through a symlink in
# ~/.claude/skills/, and abspath would resolve the repo relative to the link.
ROOT = os.environ.get("MICROHH_ROOT") or os.path.abspath(
    os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", "..", "..")
)
SRC = os.path.join(ROOT, "src")
INC = os.path.join(ROOT, "include")

if not os.path.exists(os.path.join(SRC, "model.cxx")):
    sys.exit(
        f"nav.py: {ROOT} is not a MicroHH tree (no src/model.cxx).\n"
        f"Set MICROHH_ROOT=/path/to/microhh to point it somewhere else."
    )

# Every MicroHH source file opens with the same 22-line GPL header.
LICENCE_LINES = 22

# Extensions that make up the model proper. Deliberately excludes build_*/,
# cases/, rte-rrtmgp-cpp/ -- searching those is what makes reading slow.
CODE_EXT = (".cxx", ".cu", ".h", ".cuh")


def git(*args, check=False):
    """Run git in the repo, return stdout (empty string on failure)."""
    try:
        r = subprocess.run(
            ["git", "-C", ROOT] + list(args),
            capture_output=True, text=True, timeout=60,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    if r.returncode != 0 and not check:
        return ""
    return r.stdout.rstrip("\n")


def code_files():
    """All model source files as (relpath, abspath), sorted."""
    out = []
    for d, rel in ((SRC, "src"), (INC, "include")):
        if not os.path.isdir(d):
            continue
        for fn in sorted(os.listdir(d)):
            if fn.endswith(CODE_EXT):
                out.append((f"{rel}/{fn}", os.path.join(d, fn)))
    return out


_CACHE = {}


def read(path):
    """Read a file as lines, cached."""
    if path not in _CACHE:
        try:
            with open(path, "r", errors="replace") as f:
                _CACHE[path] = f.read().splitlines()
        except OSError:
            _CACHE[path] = []
    return _CACHE[path]


def scan(pattern, files=None, flags=0):
    """Yield (relpath, lineno, text) for every line matching pattern."""
    rx = re.compile(pattern, flags)
    for rel, abspath in files if files is not None else code_files():
        for i, line in enumerate(read(abspath), 1):
            if rx.search(line):
                yield rel, i, line.rstrip()


def hdr(title):
    print(f"\n=== {title} ===")


# --------------------------------------------------------------------------
# module roster
# --------------------------------------------------------------------------

def modules():
    """
    Module name -> member name, parsed from the Model<TF> members in
    include/model.h. These are the components the timeloop drives.
    """
    out = {}
    rx = re.compile(r"std::shared_ptr<\s*(\w+)\s*<TF>\s*>\s*(\w+)\s*;")
    for line in read(os.path.join(INC, "model.h")):
        m = rx.search(line)
        if m:
            out[m.group(2)] = m.group(1)
    return out


def module_files(name):
    """
    Files belonging to a module: the base header/impl plus every variant
    (advec -> advec_2, advec_4m, ...) and kernel header.
    """
    rx = re.compile(rf"^{re.escape(name)}(_.*)?$")
    hits = []
    for rel, abspath in code_files():
        stem = os.path.splitext(os.path.basename(rel))[0]
        if rx.match(stem):
            hits.append((rel, abspath))
    return hits


def resolve(name):
    """
    Map a user-typed name onto the file stem its sources actually use.

    The Model member name is not always the file stem: member 'ib' is class
    Immersed_boundary in immersed_boundary.{h,cxx}. So try the member, then
    the lowercased class name, and keep whichever one has files.
    """
    name = name.lower()
    mods = modules()
    cands = []
    if name in mods:
        cands += [name, mods[name].lower()]
    for member, cls in mods.items():
        if cls.lower() == name:
            cands += [member, name]
    cands.append(name)  # bare file stem, e.g. 'deposition', 'source_gaussian'
    seen = []
    for c in cands:
        if c in seen:
            continue
        seen.append(c)
        if module_files(c):
            return c
    # Known member with no sources of its own (e.g. lsm -- see Gotchas).
    if name in mods or any(c.lower() == name for c in mods.values()):
        return seen[0]
    return None


# --------------------------------------------------------------------------
# commands
# --------------------------------------------------------------------------

def cmd_overview(_args):
    """Branch, divergence, module roster, timeloop order. Read this first."""
    branch = git("branch", "--show-current") or "(detached)"
    head = git("log", "-1", "--format=%h %s")
    hdr("branch")
    print(f"branch : {branch}")
    print(f"HEAD   : {head}")
    base_ref, base = branch_base()
    if base:
        ahead = git("rev-list", "--count", f"{base}..HEAD")
        nfiles = len(git("diff", "--name-only", f"{base}..HEAD").splitlines())
        print(f"base   : {base[:12]} ({base_ref})")
        print(f"delta  : {ahead} commits, {nfiles} files changed -- `nav.py branch`")
    else:
        print("base   : no upstream base found (see `nav.py branch`)")

    mods = modules()
    hdr(f"modules ({len(mods)}) -- member : class")
    for member, cls in mods.items():
        print(f"  {member:<13}: {cls}")

    hdr("timeloop order (src/model.cxx)")
    for line in timeloop_order():
        print("  " + line)

    hdr("next")
    print("  nav.py module <name>    files, lifecycle, .ini options, call sites")
    print("  nav.py branch           what this branch changed, grouped by module")
    print("  nav.py option <pat>     .ini setting -> where it is read")


def timeloop_order():
    """The sequence of module calls inside Model<TF>::exec -- the code's spine."""
    lines = read(os.path.join(SRC, "model.cxx"))
    out, inside = [], False
    rx = re.compile(r"^\s*(\w+)\s*->\s*(\w+)\s*\(")
    for line in lines:
        if re.match(r"^\s*void Model<TF>::exec", line):
            inside = True
            continue
        if inside and line.startswith("}"):
            break
        if inside:
            m = rx.match(line)
            if m:
                call = f"{m.group(1)}->{m.group(2)}()"
                if call not in out:
                    out.append(call)
    return out


def branch_base():
    """(ref, sha) of the merge-base with the most likely upstream branch."""
    branch = git("branch", "--show-current")
    cands = []
    up = git("rev-parse", "--abbrev-ref", f"{branch}@{{upstream}}") if branch else ""
    # The branch's own upstream is usually itself on the fork -- prefer a
    # mainline ref as the comparison base.
    for ref in ("origin/develop", "origin/main", "origin/master", up):
        if ref and git("rev-parse", "--verify", "--quiet", ref):
            cands.append(ref)
    for ref in cands:
        base = git("merge-base", "HEAD", ref)
        if base and base != git("rev-parse", "HEAD"):
            return ref, base
    return (cands[0] if cands else ""), ""


def cmd_module(args):
    """Everything about one module, in one screen."""
    if not args:
        sys.exit("usage: nav.py module <name>   (see `nav.py overview`)")
    raw = args[0]
    name = resolve(raw)
    if not name:
        mods = ", ".join(sorted(modules()))
        sys.exit(f"unknown module '{raw}'.\nknown: {mods}\n"
                 f"(or any file stem under src/ -- try `nav.py find {raw}`)")

    files = module_files(name)
    hdr(f"module '{name}' -- {len(files)} files")
    if not files:
        cls = modules().get(name, raw)
        print(f"  no src/{name}.* or include/{name}.* in this tree.")
        print(f"  '{name}' is declared in include/model.h but has no sources")
        print(f"  of its own on this branch -- see `nav.py sym {cls}` and")
        print(f"  `nav.py find {name}` for where it is actually referenced.")
        return
    for rel, abspath in files:
        n = len(read(abspath))
        print(f"  {rel:<42} {n:>5} lines")

    # Lifecycle: public methods on the base class.
    base_h = os.path.join(INC, f"{name}.h")
    if os.path.exists(base_h):
        hdr(f"lifecycle (include/{name}.h, public)")
        for line in class_methods(base_h):
            print("  " + line)

    # Implementations, paired with the .ini value that selects each one.
    fac = factory_map(name)
    if fac:
        hdr(f"implementations -- src/{name}.cxx factory()")
        for value, cls, ln in fac:
            print(f"  {value:<22} -> {cls:<26} :{ln}")

    # .ini options this module reads.
    opts = module_options(files)
    if opts:
        hdr(f".ini options read ({len(opts)})")
        for group, item, typ, default, loc in opts:
            d = f" default={default}" if default else " (required)"
            print(f"  [{group}] {item:<28} <{typ}>{d}")
            print(f"      {loc}")

    # Where model.cxx drives it.
    member = name
    sites = list(scan(rf"\b{re.escape(member)}\s*->\s*\w+\s*\(",
                      [("src/model.cxx", os.path.join(SRC, "model.cxx"))]))
    if sites:
        hdr(f"driven from src/model.cxx ({len(sites)} call sites)")
        for rel, ln, text in sites:
            print(f"  {ln:>5}: {text.strip()}")

    # Branch delta touching this module.
    _, base = branch_base()
    if base:
        # Match the module's own source files only -- a basename prefix test
        # would also catch things like python/lsm_input.py.
        own = {rel for rel, _ in files}
        changed = [f for f in git("diff", "--name-only", f"{base}..HEAD").splitlines()
                   if f in own]
        if changed:
            hdr("changed on this branch")
            for f in changed:
                print("  " + f)


def factory_map(name):
    """
    (selecting .ini value, class, line) for each implementation a module's
    factory can return. Pairs each make_shared with the nearest preceding
    == "value" test, which is how every MicroHH factory dispatches.
    """
    path = os.path.join(SRC, f"{name}.cxx")
    if not os.path.exists(path):
        return []
    mk = re.compile(r"std::make_shared<\s*(\w+)\s*<TF>")
    cmp_rx = re.compile(r'(\w+)\s*==\s*"([^"]*)"')
    out, pending = [], "(default)"
    for i, raw in enumerate(read(path), 1):
        line = uncomment(raw)
        c = cmp_rx.search(line)
        if c:
            pending = f'{c.group(1)}="{c.group(2)}"'
        m = mk.search(line)
        if m:
            out.append((pending, m.group(1), i))
            pending = "(default)"
    return out


def class_methods(header):
    """Public method signatures of the first class in a header."""
    out, depth, inclass, public = [], 0, False, False
    for line in read(header):
        s = line.strip()
        if re.match(r"^class \w+$|^class \w+\s*$", s) and not inclass:
            inclass = True
        if not inclass:
            continue
        if s.startswith("public:"):
            public = True
            continue
        if s.startswith(("private:", "protected:")):
            public = False
            continue
        if public and re.match(r"^[\w:<>&*\s]+\**\s*\w+\s*\(", s) and ";" in s:
            out.append(re.sub(r"\s*///<.*", "", s))
        if s.startswith("};"):
            break
    return out


OPT_RX = re.compile(
    r'get_item<\s*([\w:]+)\s*>\s*\(\s*"([^"]*)"\s*,\s*"([^"]*)"\s*'
    r'(?:,\s*"([^"]*)"\s*)?(?:,\s*([^)]*?))?\s*\)'
)


def uncomment(line):
    """
    Drop a trailing // comment so commented-out get_item calls are not
    reported as live options. Quote-aware, because option names and defaults
    are string literals that may themselves contain slashes.
    """
    out, i, in_str = [], 0, False
    while i < len(line):
        c = line[i]
        if in_str:
            if c == "\\":
                out.append(line[i:i + 2])
                i += 2
                continue
            if c == '"':
                in_str = False
        elif c == '"':
            in_str = True
        elif c == "/" and line[i:i + 2] == "//":
            break
        out.append(c)
        i += 1
    return "".join(out)


def opt_match(line):
    """Match a live (non-commented) get_item call on a line."""
    return OPT_RX.search(uncomment(line))


def module_options(files):
    """(group, item, type, default, location) for get_item calls in files."""
    seen, out = set(), []
    for rel, abspath in files:
        for i, line in enumerate(read(abspath), 1):
            m = opt_match(line)
            if not m:
                continue
            typ, group, item, _sub, default = m.groups()
            key = (group, item)
            if key in seen:
                continue
            seen.add(key)
            default = (default or "").strip()
            out.append((group, item, typ, default, f"{rel}:{i}"))
    return sorted(out)


def cmd_option(args):
    """Find where an .ini setting is read, with its type and default."""
    if not args:
        sys.exit('usage: nav.py option <pattern>   e.g. option swchemistry')
    pat = args[0]
    rx = re.compile(pat, re.I)
    rows = []
    for rel, abspath in code_files():
        for i, line in enumerate(read(abspath), 1):
            m = opt_match(line)
            if not m:
                continue
            typ, group, item, _sub, default = m.groups()
            if rx.search(item) or rx.search(group):
                rows.append((group, item, typ, (default or "").strip(),
                             f"{rel}:{i}"))
    if not rows:
        print(f"no .ini option matching '{pat}'")
        print("(searched every get_item<> call in src/ and include/)")
        return
    hdr(f".ini options matching '{pat}' ({len(rows)})")
    for group, item, typ, default, loc in sorted(set(rows)):
        d = f"default={default}" if default else "REQUIRED"
        print(f"  [{group}] {item}")
        print(f"      type=<{typ}>  {d}")
        print(f"      read at {loc}")


def cmd_switches(args):
    """All sw* configuration switches, with the values the factory accepts."""
    filt = args[0].lower() if args else None
    rows = {}
    for rel, abspath in code_files():
        for i, line in enumerate(read(abspath), 1):
            m = opt_match(line)
            if not m:
                continue
            typ, group, item, _sub, default = m.groups()
            if not item.startswith("sw"):
                continue
            if filt and filt not in group.lower() and filt not in item.lower():
                continue
            rows[(group, item)] = (typ, (default or "").strip(), f"{rel}:{i}")
    hdr(f"configuration switches ({len(rows)})")
    last = None
    for (group, item) in sorted(rows):
        typ, default, loc = rows[(group, item)]
        if group != last:
            print(f"\n  [{group}]")
            last = group
        d = f"default={default}" if default else "REQUIRED"
        print(f"    {item:<26} <{typ}>  {d:<18} {loc}")


def cmd_branch(args):
    """What the checked-out branch changed relative to upstream."""
    ref, base = branch_base()
    branch = git("branch", "--show-current") or "(detached)"
    if not base:
        print(f"branch {branch}: no upstream base to compare against")
        return
    hdr(f"branch '{branch}' vs {ref} (base {base[:12]})")
    stat = git("diff", "--shortstat", f"{base}..HEAD")
    print(f"  {stat.strip()}")
    print(f"  {git('rev-list', '--count', f'{base}..HEAD')} commits")

    if "--commits" in args:
        hdr("commits")
        for line in git("log", "--oneline", "--no-decorate",
                        f"{base}..HEAD").splitlines():
            print("  " + line)
        return

    # Group changed files by module so the delta reads as physics, not paths.
    mods = set(modules())
    groups = {}
    for line in git("diff", "--numstat", f"{base}..HEAD").splitlines():
        parts = line.split("\t")
        if len(parts) != 3:
            continue
        add, rem, path = parts
        stem = os.path.splitext(os.path.basename(path))[0]
        owner = "other"
        for m in sorted(mods, key=len, reverse=True):
            if stem == m or stem.startswith(m + "_"):
                owner = m
                break
        else:
            if not path.startswith(("src/", "include/")):
                owner = path.split("/")[0] + "/"
        groups.setdefault(owner, []).append((path, add, rem))

    hdr("changed files by module")
    for owner in sorted(groups, key=lambda k: -sum(
            int(a) for _, a, r in groups[k] if a.isdigit())):
        tot = sum(int(a) for _, a, _ in groups[owner] if a.isdigit())
        print(f"\n  {owner}  (+{tot})")
        for path, add, rem in sorted(groups[owner]):
            print(f"    +{add:<6} -{rem:<6} {path}")

    hdr("next")
    print("  nav.py branch --commits    commit log")
    print("  nav.py module <name>       drill into one module")


def method_defs(path):
    """
    {method: (line, guard)} for Class<TF>::method definitions in a file,
    where guard is the innermost USECUDA #ifdef/#ifndef in effect.
    """
    out, stack = {}, []
    rx = re.compile(r"^\s*(?:\w[\w:<>&*\s]*?)?\b\w+<TF>::(\w+)\s*\(")
    for i, line in enumerate(read(path), 1):
        s = line.strip()
        if s.startswith("#if"):
            if "USECUDA" in s:
                stack.append("#ifdef USECUDA" if s.startswith("#ifdef")
                             else "#ifndef USECUDA")
            else:
                stack.append("")
        elif s.startswith("#else") and stack:
            cur = stack[-1]
            stack[-1] = ("#ifndef USECUDA" if cur == "#ifdef USECUDA"
                         else "#ifdef USECUDA" if cur == "#ifndef USECUDA" else "")
        elif s.startswith("#endif") and stack:
            stack.pop()
        m = rx.match(line)
        if m and m.group(1) not in out:
            guard = next((g for g in reversed(stack) if g), "-")
            out[m.group(1)] = (i, guard)
    return out


def cmd_pair(args):
    """CPU vs GPU: which methods the .cu file overrides for USECUDA builds."""
    if not args:
        sys.exit("usage: nav.py pair <module>")
    name = resolve(args[0])
    if not name:
        sys.exit(f"unknown module '{args[0]}'")
    cxx = os.path.join(SRC, f"{name}.cxx")
    cu = os.path.join(SRC, f"{name}.cu")
    if not os.path.exists(cxx) and not os.path.exists(cu):
        sys.exit(f"no src/{name}.cxx or src/{name}.cu")
    c = method_defs(cxx) if os.path.exists(cxx) else {}
    g = method_defs(cu) if os.path.exists(cu) else {}

    hdr(f"'{name}' CPU/GPU method map")
    print("  A method present in both is defined TWICE: the .cxx copy is")
    print("  compiled only when USECUDA is off. Read the side you build.\n")
    print(f"  {'method':<30} {'src/'+name+'.cxx':<22} {'src/'+name+'.cu':<18} verdict")
    for m in sorted(set(c) | set(g)):
        cl = f"{c[m][0]} {c[m][1]}" if m in c else "-"
        gl = f"{g[m][0]} {g[m][1]}" if m in g else "-"
        if m in c and m in g:
            verdict = "GPU OVERRIDES"
        elif m in g:
            verdict = "GPU only"
        else:
            verdict = "shared" if c[m][1] == "-" else "CPU only"
        print(f"  {m:<30} {cl:<22} {gl:<18} {verdict}")


def cmd_sym(args):
    """Locate a symbol's definition: class, struct, enum, or method."""
    if not args:
        sys.exit("usage: nav.py sym <name>")
    name = args[0]
    n = re.escape(name)
    pats = [
        (rf"^\s*(template\s*<[^>]*>\s*)?(class|struct)\s+{n}\b", "type"),
        (rf"^\s*enum(\s+class)?\s+{n}\b", "enum"),
        (rf"\b\w+<TF>::{n}\s*\(", "method"),
        (rf"^\s*[\w:<>&*\s]+\b{n}\s*\(", "function"),
    ]
    found = False
    for pat, kind in pats:
        rows = list(scan(pat))
        if not rows:
            continue
        found = True
        hdr(f"{kind} '{name}' ({len(rows)})")
        for rel, ln, text in rows[:40]:
            print(f"  {rel}:{ln}: {text.strip()[:110]}")
        if len(rows) > 40:
            print(f"  ... {len(rows) - 40} more")
    if not found:
        print(f"no definition of '{name}' found -- try `nav.py find {name}`")


def cmd_find(args):
    """Scoped regex search over src/ + include/ only."""
    if not args:
        sys.exit("usage: nav.py find <regex> [--ext .cu] [--in chemistry]")
    pat = args[0]
    ext = args[args.index("--ext") + 1] if "--ext" in args else None
    sub = args[args.index("--in") + 1] if "--in" in args else None
    files = [(r, a) for r, a in code_files()
             if (not ext or r.endswith(ext)) and (not sub or sub in r)]
    rows = list(scan(pat, files))
    hdr(f"'{pat}' -- {len(rows)} hits in {len(files)} files")
    for rel, ln, text in rows[:120]:
        print(f"  {rel}:{ln}: {text.strip()[:120]}")
    if len(rows) > 120:
        print(f"  ... {len(rows) - 120} more (narrow the pattern or use --ext)")


def cmd_show(args):
    """Print a file with the 22-line GPL header stripped."""
    if not args:
        sys.exit("usage: nav.py show <file> [start] [count]")
    path = args[0]
    if not os.path.isabs(path):
        path = os.path.join(ROOT, path)
    if not os.path.exists(path):
        sys.exit(f"no such file: {args[0]}")
    lines = read(path)
    start = int(args[1]) if len(args) > 1 else LICENCE_LINES + 1
    count = int(args[2]) if len(args) > 2 else 120
    for i in range(start, min(start + count, len(lines) + 1)):
        print(f"{i:>5}\t{lines[i - 1]}")
    if start + count <= len(lines):
        print(f"... {len(lines) - (start + count) + 1} more lines "
              f"(of {len(lines)})")


COMMANDS = {
    "overview": cmd_overview,
    "module": cmd_module,
    "option": cmd_option,
    "switches": cmd_switches,
    "branch": cmd_branch,
    "pair": cmd_pair,
    "sym": cmd_sym,
    "find": cmd_find,
    "show": cmd_show,
}


def main():
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help", "help"):
        print(__doc__.strip())
        print("\ncommands:")
        for name, fn in COMMANDS.items():
            print(f"  {name:<10} {fn.__doc__.strip().splitlines()[0]}")
        print(f"\nrepo: {ROOT}")
        return
    cmd = sys.argv[1]
    if cmd not in COMMANDS:
        sys.exit(f"unknown command '{cmd}' (try: {', '.join(COMMANDS)})")
    COMMANDS[cmd](sys.argv[2:])


if __name__ == "__main__":
    main()
