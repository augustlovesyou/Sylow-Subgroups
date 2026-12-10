#!/usr/bin/env python3
"""
sylow_app.py -- order and Sylow subgroups of a permutation group G <= S_n.

INPUT NOTATION (all user-facing points are 1-based, 1..n)
    A permutation is written in DISJOINT CYCLE notation, e.g.
        (1 2 3)(4 5)        cycle 1->2->3->1 and swap 4<->5
        (1,2,3)(4,5)        commas are allowed instead of spaces
        ()   or   id        the identity
    The cycle (a1 a2 ... ak) sends a1->a2, a2->a3, ..., ak->a1.
    Points not mentioned are fixed.  Singleton cycles such as (3) are allowed.
    Because only DISJOINT cycles are accepted, no composition-order convention
    is involved in reading input: every point may appear at most once per
    permutation.  (Invalid: (1 2)(2 3), (1 1), (0 1), (1 9) when n = 4.)

WHAT IS COMPUTED
    * |G| and its prime factorisation        (SymPy: Schreier-Sims + factorint)
    * for each prime p dividing |G|:
        - one Sylow p-subgroup P, as generators  (SymPy: sylow_subgroup)
        - the number n_p of Sylow p-subgroups     (OUR OWN code: size of the
          orbit of P under conjugation by the generators of G, so
          n_p = |G : N_G(P)|, hence |N_G(P)| = |G| / n_p)
    Every result is checked:  |P| = p^k exactly, P <= G, n_p = 1 (mod p),
    n_p divides |G|/p^k.  With --verify, n_p is also recomputed independently
    from the normalizer found by SymPy's backtrack search.

Run  python sylow_app.py --help  for usage.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

from sympy import factorint
from sympy.combinatorics import Permutation, PermutationGroup
from sympy.combinatorics.named_groups import (
    AlternatingGroup,
    CyclicGroup,
    DihedralGroup,
    SymmetricGroup,
)

# --------------------------------------------------------------------------
# Errors and limits
# --------------------------------------------------------------------------


class InputError(ValueError):
    """The user supplied something that is not a valid input."""


# Safety limits so the program fails loudly instead of eating all memory.
# (Total number of group elements held while counting conjugates of P.)
DEFAULT_MAX_WORK = 3_000_000

# --------------------------------------------------------------------------
# Presets
# --------------------------------------------------------------------------

# Standard generators of the Mathieu groups, 1-based cycle notation, as used
# by GAP's MathieuGroup(11) and MathieuGroup(12).
_M11_GENS = ["(1 2 3 4 5 6 7 8 9 10 11)", "(3 7 11 8)(4 10 5 6)"]
_M12_GENS = _M11_GENS + ["(1 12)(2 11)(3 6)(4 8)(5 9)(7 10)"]

MATHIEU_PRESETS: Dict[str, Tuple[int, List[str]]] = {
    "M11": (11, _M11_GENS),
    "M12": (12, _M12_GENS),
}
MATHIEU_ORDERS = {"M11": 7920, "M12": 95040}

PRESET_HELP = (
    "M11, M12 (Mathieu groups); S<n> symmetric, A<n> alternating, "
    "C<n> cyclic of order n, D<n> dihedral of order 2n  (e.g. S5, A6, C12, D8)"
)

_FAMILY_RE = re.compile(r"^([SACD])([0-9]+)$", re.ASCII)


# --------------------------------------------------------------------------
# Parsing and validation
# --------------------------------------------------------------------------

_CYCLE_RE = re.compile(r"\(([^()]*)\)")
_INT_RE = re.compile(r"[0-9]+", re.ASCII)


def parse_degree(value: Any) -> int:
    """Validate n (the number of points)."""
    if isinstance(value, bool):
        raise InputError("n must be a positive integer")
    if isinstance(value, int):
        n = value
    else:
        text = str(value).strip()
        if not _INT_RE.fullmatch(text):
            raise InputError(f"n must be a positive integer, got {value!r}")
        n = int(text)
    if n < 1:
        raise InputError(f"n must be at least 1, got {n}")
    return n


def parse_permutation(text: str, n: int) -> Permutation:
    """
    Parse ONE permutation in disjoint-cycle notation on {1..n} and return a
    SymPy Permutation of size n (SymPy itself is 0-based; we shift by one).
    Raises InputError with a precise message on any problem.
    """
    s = text.strip()
    if not s:
        raise InputError("empty permutation (write () for the identity)")
    if s.lower() in ("()", "id"):
        return Permutation(list(range(n)))

    cycles = _CYCLE_RE.findall(s)
    leftover = _CYCLE_RE.sub("", s).strip()
    if leftover or not cycles:
        raise InputError(
            f"cannot parse {text!r}: unexpected text {leftover!r} "
            "(expected cycles like (1 2 3)(4 5); check parentheses)"
        )

    seen: Dict[int, int] = {}
    zero_based_cycles: List[List[int]] = []
    for raw in cycles:
        body = raw.strip()
        if not body:
            raise InputError(
                f"empty cycle '()' inside {text!r} (use it only alone, for the identity)"
            )
        tokens = re.split(r"[,\s]+", body)
        cycle: List[int] = []
        for tok in tokens:
            if not _INT_RE.fullmatch(tok):
                raise InputError(
                    f"{tok!r} in {text!r} is not a positive integer "
                    "(points are integers 1..n; check for stray commas)"
                )
            pt = int(tok)
            if not 1 <= pt <= n:
                raise InputError(f"point {pt} in {text!r} is outside 1..{n}")
            if pt in seen:
                raise InputError(
                    f"point {pt} appears more than once in {text!r}; "
                    "cycles must be disjoint and each point may appear only once"
                )
            seen[pt] = 1
            cycle.append(pt - 1)
        zero_based_cycles.append(cycle)

    arr = list(range(n))
    for cyc in zero_based_cycles:
        k = len(cyc)
        for i in range(k):
            arr[cyc[i]] = cyc[(i + 1) % k]  # a_i -> a_{i+1}
    return Permutation(arr)  # SymPy re-validates that arr is a bijection


def split_generator_specs(specs: Sequence[str]) -> List[str]:
    """Allow several permutations in one string, separated by ';' or newlines."""
    pieces: List[str] = []
    for spec in specs:
        for part in re.split(r"[;\n]", spec):
            if part.strip():
                pieces.append(part.strip())
    return pieces


def parse_generators(n: int, specs: Sequence[str]) -> List[Permutation]:
    pieces = split_generator_specs(specs)
    if not pieces:
        raise InputError("no generators given (write () for the trivial group)")
    return [parse_permutation(p, n) for p in pieces]


def format_permutation(perm: Permutation) -> str:
    """Disjoint-cycle string, 1-based, fixed points omitted; identity is '()'."""
    cycles = perm.cyclic_form  # 0-based, non-trivial cycles only
    if not cycles:
        return "()"
    return "".join("(" + " ".join(str(i + 1) for i in c) + ")" for c in cycles)


def preset_group(name: str) -> Tuple[int, List[Permutation], str]:
    """Return (degree, generators, canonical label) for a preset name."""
    key = name.strip().upper()
    if key in MATHIEU_PRESETS:
        n, gens = MATHIEU_PRESETS[key]
        return n, parse_generators(n, gens), key
    m = _FAMILY_RE.match(key)
    if not m:
        raise InputError(f"unknown preset {name!r}; available: {PRESET_HELP}")
    kind, k = m.group(1), int(m.group(2))
    if k < 1:
        raise InputError(f"preset {name!r}: parameter must be at least 1")
    if kind == "S":
        G = SymmetricGroup(k)
    elif kind == "A":
        G = AlternatingGroup(k)
    elif kind == "C":
        G = CyclicGroup(k)
    else:
        G = DihedralGroup(k)
    return G.degree, list(G.generators), key


# --------------------------------------------------------------------------
# Counting Sylow subgroups (our own algorithm)
# --------------------------------------------------------------------------


def _inverse(arr: Sequence[int]) -> Tuple[int, ...]:
    inv = [0] * len(arr)
    for i, x in enumerate(arr):
        inv[x] = i
    return tuple(inv)


def count_conjugates(
    n: int,
    g_arrays: Sequence[Sequence[int]],
    p_elements: Sequence[Tuple[int, ...]],
    max_work: int = DEFAULT_MAX_WORK,
) -> int:
    """
    Size of the orbit of the subgroup P (given as the full list of its
    elements, as array forms) under conjugation by the group generated by
    g_arrays.  By the orbit-stabiliser theorem this is |G : N_G(P)|.

    The orbit is built by breadth-first search.  A subgroup is stored as a
    frozenset of its elements, so equality of subgroups is exact set equality.
    Conjugating by the generators alone reaches the whole orbit, because G is
    finite (the inverse of a generator is a power of it).
    """
    gens = [(tuple(g), _inverse(g)) for g in g_arrays]
    start = frozenset(p_elements)
    seen = {start}
    frontier = [start]
    while frontier:
        next_frontier = []
        for subgroup in frontier:
            for g, g_inv in gens:
                # (g x g^-1)(i) = g[ x[ g_inv[i] ] ]
                conj = frozenset(tuple(g[x[j]] for j in g_inv) for x in subgroup)
                if conj not in seen:
                    seen.add(conj)
                    next_frontier.append(conj)
                    if len(seen) * len(start) > max_work:
                        raise RuntimeError(
                            "too many Sylow subgroups to enumerate "
                            f"(work limit {max_work} reached); "
                            "this group is too large for the orbit method"
                        )
        frontier = next_frontier
    return len(seen)


def normalizer_order_by_search(G: PermutationGroup, P: PermutationGroup) -> int:
    """
    Independent check: |N_G(P)| from SymPy's backtrack subgroup search with the
    property 'g P g^-1 <= P' (equivalent to g in N_G(P) for finite P).
    Exponential in the worst case -- intended for --verify / testing.
    """
    p_gens = list(P.generators)

    def normalizes(g: Permutation) -> bool:
        g_inv = ~g
        return all(P.contains(g * h * g_inv) for h in p_gens)

    return int(G.subgroup_search(normalizes).order())


# --------------------------------------------------------------------------
# Main computation
# --------------------------------------------------------------------------


def _at_degree(perm: Permutation, n: int) -> Permutation:
    if perm.size == n:
        return perm
    if perm.size < n:
        return Permutation(list(perm.array_form) + list(range(perm.size, n)))
    raise RuntimeError("internal error: permutation larger than degree")


def analyze(
    n: int,
    gens: Sequence[Permutation],
    *,
    label: Optional[str] = None,
    verify: bool = False,
    max_work: int = DEFAULT_MAX_WORK,
) -> Dict[str, Any]:
    """
    Compute |G|, its factorisation, and for each prime p | |G| the number of
    Sylow p-subgroups and generators of one of them.  Returns a plain dict.
    """
    gens = [_at_degree(g, n) for g in gens]
    G = PermutationGroup(gens)
    order = int(G.order())
    factorization = factorint(order)  # {} when order == 1

    primes: List[Dict[str, Any]] = []
    for p in sorted(factorization):
        k = factorization[p]
        sylow_order = p**k
        cofactor = order // sylow_order

        P = G.sylow_subgroup(p)
        p_gens = [_at_degree(g, n) for g in P.generators]
        P = PermutationGroup(p_gens)

        # --- checks that P really is a Sylow p-subgroup of G ---------------
        if int(P.order()) != sylow_order:
            raise RuntimeError(f"internal check failed: |P| != {p}^{k}")
        if not all(G.contains(g) for g in p_gens):
            raise RuntimeError("internal check failed: P is not contained in G")

        # --- count the Sylow p-subgroups (our own orbit computation) -------
        if sylow_order > max_work:
            raise RuntimeError(
                f"Sylow {p}-subgroup has order {sylow_order}, too large to "
                f"enumerate (work limit {max_work})"
            )
        p_elements = [tuple(a) for a in P.generate(af=True)]
        if len(p_elements) != sylow_order:
            raise RuntimeError("internal check failed: wrong number of elements in P")
        n_p = count_conjugates(
            n, [g.array_form for g in G.generators], p_elements, max_work
        )

        # --- Sylow's theorems as consistency checks ------------------------
        if n_p % p != 1 % p:
            raise RuntimeError(f"internal check failed: n_{p} = {n_p} is not 1 mod {p}")
        if cofactor % n_p != 0:
            raise RuntimeError(
                f"internal check failed: n_{p} = {n_p} does not divide {cofactor}"
            )

        entry: Dict[str, Any] = {
            "prime": p,
            "exponent": k,
            "sylow_order": sylow_order,
            "num_sylow_subgroups": n_p,
            "normalizer_order": order // n_p,
            "sylow_generators": [format_permutation(g) for g in p_gens],
        }
        if verify:
            n_order = normalizer_order_by_search(G, P)
            if n_order != order // n_p:
                raise RuntimeError(
                    f"VERIFY FAILED for p={p}: orbit method gives |N|={order // n_p}, "
                    f"subgroup search gives |N|={n_order}"
                )
            entry["verified_by_normalizer_search"] = True
        primes.append(entry)

    return {
        "label": label,
        "degree": n,
        "generators": [format_permutation(g) for g in G.generators],
        "order": order,
        "factorization": {str(p): e for p, e in sorted(factorization.items())},
        "factorization_string": factor_string(factorization),
        "primes": primes,
    }


def factor_string(factorization: Dict[int, int]) -> str:
    if not factorization:
        return "1"
    parts = [f"{p}^{e}" if e > 1 else f"{p}" for p, e in sorted(factorization.items())]
    return " * ".join(parts)


# --------------------------------------------------------------------------
# Presentation
# --------------------------------------------------------------------------


def render_text(res: Dict[str, Any]) -> str:
    lines: List[str] = []
    title = f"Group {res['label']}" if res.get("label") else "Group G"
    lines.append(f"{title}  (subgroup of S_{res['degree']})")
    lines.append("Generators:")
    for g in res["generators"]:
        lines.append(f"  {g}")
    lines.append(f"|G| = {res['order']} = {res['factorization_string']}")
    if not res["primes"]:
        lines.append("G is trivial: no primes divide |G|, so there are no Sylow subgroups to report.")
    for e in res["primes"]:
        p, k = e["prime"], e["exponent"]
        lines.append("")
        lines.append(f"p = {p}:  Sylow {p}-subgroup order {p}^{k} = {e['sylow_order']}")
        lines.append(f"  number of Sylow {p}-subgroups: {e['num_sylow_subgroups']}"
                     f"   (|N_G(P)| = {e['normalizer_order']})")
        if e.get("verified_by_normalizer_search"):
            lines.append("  cross-checked with SymPy normalizer search: OK")
        lines.append(f"  generators of one Sylow {p}-subgroup:")
        for g in e["sylow_generators"]:
            lines.append(f"    {g}")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Command line / interactive interface
# --------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="sylow_app.py",
        description="Order and Sylow subgroups of a subgroup G of S_n "
        "(points are 1..n, permutations in disjoint-cycle notation).",
        epilog="Examples:\n"
        "  python sylow_app.py --preset M11\n"
        "  python sylow_app.py -n 5 --gens '(1 2 3 4 5)' '(1 2)'\n"
        "  python sylow_app.py -n 6 --gens '(1 2 3)(4 5 6); (1 4)(2 5)(3 6)' --json\n"
        "  python sylow_app.py            # interactive mode",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--preset", metavar="NAME", help=f"standard group: {PRESET_HELP}")
    ap.add_argument("-n", "--degree", metavar="N", help="number of points n (with --gens)")
    ap.add_argument(
        "--gens",
        nargs="+",
        metavar="PERM",
        help="generators in disjoint-cycle notation, e.g. '(1 2 3)(4 5)'; "
        "several may be given as separate arguments or separated by ';'",
    )
    ap.add_argument("--verify", action="store_true",
                    help="cross-check each n_p with SymPy's normalizer search (slow for big groups)")
    ap.add_argument("--json", action="store_true", help="print JSON instead of text")
    ap.add_argument("--max-work", type=int, default=DEFAULT_MAX_WORK, metavar="W",
                    help=f"safety limit on elements held while counting (default {DEFAULT_MAX_WORK})")
    return ap


def _interactive() -> Tuple[int, List[Permutation], Optional[str]]:
    print("Sylow subgroup calculator -- points are 1..n, cycles like (1 2 3)(4 5).")
    print(f"Standard groups: {PRESET_HELP}")
    choice = input("Enter a preset name, or press Enter to type your own generators: ").strip()
    if choice:
        n, gens, label = preset_group(choice)
        return n, gens, label
    n = parse_degree(input("n (number of points): "))
    print("Enter one generator per line; finish with an empty line. Use () for the identity.")
    specs: List[str] = []
    while True:
        line = input("  generator> ")
        if not line.strip():
            break
        specs.append(line)
    return n, parse_generators(n, specs), None


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    try:
        if args.preset and (args.gens or args.degree):
            raise InputError("use either --preset, or -n together with --gens, not both")
        if args.preset:
            n, gens, label = preset_group(args.preset)
        elif args.gens or args.degree:
            if not (args.gens and args.degree):
                raise InputError("both -n and --gens are required")
            n = parse_degree(args.degree)
            gens = parse_generators(n, args.gens)
            label = None
        else:
            try:
                n, gens, label = _interactive()
            except EOFError:
                raise InputError("input ended before a group was fully specified")
        result = analyze(n, gens, label=label, verify=args.verify, max_work=args.max_work)
    except InputError as exc:
        print(f"input error: {exc}", file=sys.stderr)
        return 2
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if label in MATHIEU_ORDERS and result["order"] != MATHIEU_ORDERS[label]:
        print(f"error: preset {label} produced order {result['order']}, "
              f"expected {MATHIEU_ORDERS[label]}", file=sys.stderr)
        return 1

    print(json.dumps(result, indent=2) if args.json else render_text(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
