"""
Tests for sylow_app.py.   Run:  python -m unittest -v test_sylow_app

Ground truth comes from three sources that do NOT use the program's own
counting code:
  1. hand-derived Sylow counts for small groups (S3, S4, A4, A5, S5, D5, ...),
  2. brute force over all group elements for random subgroups of S_n,
  3. SymPy's backtrack normalizer search (the --verify path).
"""
import random
import unittest

from sympy import factorint
from sympy.combinatorics import Permutation, PermutationGroup

import sylow_app as app


def counts(res):
    return {e["prime"]: e["num_sylow_subgroups"] for e in res["primes"]}


def run_preset(name, verify=False):
    n, gens, label = app.preset_group(name)
    return app.analyze(n, gens, label=label, verify=verify)


class TestParser(unittest.TestCase):
    def test_valid_inputs(self):
        cases = [
            ("(1 2 3)(4 5)", 5, [1, 2, 0, 4, 3]),
            ("(1,2,3)(4,5)", 5, [1, 2, 0, 4, 3]),
            ("  ( 1   2 )  ", 3, [1, 0, 2]),
            ("()", 4, [0, 1, 2, 3]),
            ("id", 4, [0, 1, 2, 3]),
            ("(3)", 3, [0, 1, 2]),
            ("(1 2)(3)", 3, [1, 0, 2]),
            ("(1 2 3)", 3, [1, 2, 0]),     # 1->2->3->1
            ("(1)", 1, [0]),
        ]
        for text, n, expected in cases:
            with self.subTest(text=text):
                self.assertEqual(app.parse_permutation(text, n).array_form, expected)

    def test_invalid_inputs(self):
        bad = [
            ("", 3), ("   ", 3), ("(1 2", 3), ("1 2)", 3), ("(1 2))", 3),
            ("((1 2))", 3), ("(0 1)", 3), ("(1 4)", 3), ("(1 2)(2 3)", 3),
            ("(1 1)", 3), ("(1 2)(1)", 3), ("(1 a)", 3), ("(1 2)x", 3),
            ("x(1 2)", 3), ("()(1 2)", 3), ("(1,2,)", 3), ("(,1 2)", 3),
            ("(-1 2)", 3), ("(1.5 2)", 3), ("(1 2)(3 4)", 3),
            ("(\u0661 \u0662)", 3),            # Arabic-Indic digits
            ("1 2 3", 3), ("[1 2]", 3), ("(1;2)", 3),
        ]
        for text, n in bad:
            with self.subTest(text=text):
                with self.assertRaises(app.InputError):
                    app.parse_permutation(text, n)

    def test_degree(self):
        self.assertEqual(app.parse_degree("7"), 7)
        self.assertEqual(app.parse_degree(7), 7)
        for bad in ["0", "-3", "abc", "2.5", "", True, "\u0663"]:
            with self.subTest(bad=bad):
                with self.assertRaises(app.InputError):
                    app.parse_degree(bad)

    def test_generator_splitting(self):
        gens = app.parse_generators(4, ["(1 2); (3 4)", "(1 2 3 4)\n()"])
        self.assertEqual(len(gens), 4)
        with self.assertRaises(app.InputError):
            app.parse_generators(4, [])
        with self.assertRaises(app.InputError):
            app.parse_generators(4, [" ; "])

    def test_roundtrip_format_parse(self):
        rng = random.Random(1)
        for n in range(1, 15):
            for _ in range(20):
                arr = list(range(n))
                rng.shuffle(arr)
                p = Permutation(arr)
                s = app.format_permutation(p)
                self.assertEqual(app.parse_permutation(s, n), p, (n, arr, s))
        self.assertEqual(app.format_permutation(Permutation(list(range(5)))), "()")
        self.assertEqual(app.format_permutation(Permutation([[0, 1, 2]], size=12)), "(1 2 3)")


class TestKnownCounts(unittest.TestCase):
    """Hand-derived values (see comments)."""

    def check(self, name, order, expected):
        res = run_preset(name, verify=True)
        self.assertEqual(res["order"], order)
        self.assertEqual(counts(res), expected)

    def test_S3(self):   self.check("S3", 6, {2: 3, 3: 1})
    def test_S4(self):   self.check("S4", 24, {2: 3, 3: 4})        # D4 x3 ; four 3-subgroups
    def test_A4(self):   self.check("A4", 12, {2: 1, 3: 4})        # V4 normal
    def test_A5(self):   self.check("A5", 60, {2: 5, 3: 10, 5: 6})
    def test_S5(self):   self.check("S5", 120, {2: 15, 3: 10, 5: 6})
    def test_D5(self):   self.check("D5", 10, {2: 5, 5: 1})
    def test_C6(self):   self.check("C6", 6, {2: 1, 3: 1})
    def test_C1(self):   self.check("C1", 1, {})

    def test_S6_odd_primes(self):
        # n_5 = 144 five-cycles / 4 = 36 ; n_3 = splittings of 6 points into 2 triples = 10
        res = run_preset("S6", verify=True)
        self.assertEqual(res["order"], 720)
        self.assertEqual(counts(res)[5], 36)
        self.assertEqual(counts(res)[3], 10)

    def test_p_group_has_one_sylow(self):
        res = app.analyze(8, app.parse_generators(8, ["(1 2 3 4 5 6 7 8)", "(1 2)"])[:1])
        self.assertEqual(counts(res), {2: 1})


class TestPresets(unittest.TestCase):
    def test_family_orders(self):
        from math import factorial
        for k in range(1, 8):
            self.assertEqual(run_preset(f"S{k}")["order"], factorial(k))
            self.assertEqual(run_preset(f"A{k}")["order"], 1 if k <= 2 else factorial(k) // 2)
            self.assertEqual(run_preset(f"C{k}")["order"], k)
            self.assertEqual(run_preset(f"D{k}")["order"], 2 * k)

    def test_bad_preset(self):
        for bad in ["M13", "X5", "S", "S-1", "", "S0"]:
            with self.subTest(bad=bad):
                with self.assertRaises(app.InputError):
                    app.preset_group(bad)

    def test_case_insensitive(self):
        self.assertEqual(run_preset("m11")["order"], 7920)

    def test_M11(self):
        res = run_preset("M11", verify=True)
        self.assertEqual(res["order"], 7920)
        self.assertEqual(res["factorization"], {"2": 4, "3": 2, "5": 1, "11": 1})
        self.assertEqual(res["degree"], 11)

    def test_M12(self):
        res = run_preset("M12", verify=True)
        self.assertEqual(res["order"], 95040)
        self.assertEqual(res["factorization"], {"2": 6, "3": 3, "5": 1, "11": 1})
        self.assertEqual(res["degree"], 12)

    # Regression values: agreed by the orbit method, SymPy's normalizer search,
    # and an element-by-element normalizer count (three independent methods).
    def test_M11_counts(self):
        self.assertEqual(counts(run_preset("M11")), {2: 495, 3: 55, 5: 396, 11: 144})

    def test_M12_counts(self):
        self.assertEqual(counts(run_preset("M12")), {2: 1485, 3: 880, 5: 2376, 11: 1728})


class TestAgainstBruteForce(unittest.TestCase):
    """Random subgroups of S_n: compare n_p with a from-scratch element-wise count."""

    @staticmethod
    def brute_force_np(n, gens, p):
        G = PermutationGroup(gens)
        order = int(G.order())
        k = factorint(order)[p]
        P = G.sylow_subgroup(p)
        P_set = {tuple(a) for a in P.generate(af=True)}
        assert len(P_set) == p**k
        # |N_G(P)| = #{g in G : g P g^-1 = P}, checked element by element
        N = 0
        for ga in G.generate(af=True):
            g = tuple(ga)
            ginv = [0] * n
            for i, x in enumerate(g):
                ginv[x] = i
            conj = {tuple(g[x[j]] for j in ginv) for x in P_set}
            if conj == P_set:
                N += 1
        assert order % N == 0
        return order // N

    def test_random_groups(self):
        rng = random.Random(20260101)
        checked = 0
        for _ in range(60):
            n = rng.randint(3, 7)
            k = rng.randint(1, 3)
            gens = []
            for _ in range(k):
                arr = list(range(n))
                rng.shuffle(arr)
                gens.append(Permutation(arr))
            res = app.analyze(n, gens, verify=True)
            for e in res["primes"]:
                expected = self.brute_force_np(n, gens, e["prime"])
                self.assertEqual(e["num_sylow_subgroups"], expected, (n, gens, e["prime"]))
                checked += 1
        self.assertGreater(checked, 80)

    def test_sylow_output_is_a_sylow_subgroup(self):
        """Re-parse the printed generators and check they give a subgroup of the right order."""
        rng = random.Random(7)
        for _ in range(30):
            n = rng.randint(3, 8)
            gens = []
            for _ in range(2):
                arr = list(range(n))
                rng.shuffle(arr)
                gens.append(Permutation(arr))
            res = app.analyze(n, gens)
            G = PermutationGroup(gens)
            for e in res["primes"]:
                parsed = app.parse_generators(n, e["sylow_generators"])
                P = PermutationGroup(parsed)
                self.assertEqual(int(P.order()), e["sylow_order"])
                self.assertTrue(all(G.contains(g) for g in parsed))
                self.assertEqual(e["sylow_order"], e["prime"] ** e["exponent"])


class TestEdgeCases(unittest.TestCase):
    def test_trivial_group(self):
        res = app.analyze(5, app.parse_generators(5, ["()"]))
        self.assertEqual(res["order"], 1)
        self.assertEqual(res["primes"], [])
        self.assertIn("trivial", app.render_text(res))

    def test_n1(self):
        res = app.analyze(1, app.parse_generators(1, ["()"]))
        self.assertEqual(res["order"], 1)

    def test_generators_not_covering_all_points(self):
        res = app.analyze(10, app.parse_generators(10, ["(1 2 3)"]))
        self.assertEqual(res["order"], 3)
        self.assertEqual(counts(res), {3: 1})

    def test_intransitive_product(self):
        # S3 x S3 on 6 points: order 36, n_2 = 3*3 = 9, n_3 = 1
        res = app.analyze(6, app.parse_generators(6, ["(1 2 3)", "(1 2)", "(4 5 6)", "(4 5)"]), verify=True)
        self.assertEqual(res["order"], 36)
        self.assertEqual(counts(res), {2: 9, 3: 1})

    def test_dihedral_18_regression(self):
        # sylow_subgroup(2) raised IndexError for D18 in old SymPy releases
        res = run_preset("D18", verify=True)
        self.assertEqual(res["order"], 36)
        self.assertEqual(counts(res), {2: 9, 3: 1})

    def test_work_limit_triggers(self):
        with self.assertRaises(RuntimeError):
            n, gens, _ = app.preset_group("S6")
            app.analyze(n, gens, max_work=10)


class TestCLI(unittest.TestCase):
    def run_cli(self, argv):
        import io, contextlib
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = app.main(argv)
        return code, out.getvalue(), err.getvalue()

    def test_preset(self):
        code, out, _ = self.run_cli(["--preset", "S4"])
        self.assertEqual(code, 0)
        self.assertIn("|G| = 24 = 2^3 * 3", out)

    def test_gens(self):
        code, out, _ = self.run_cli(["-n", "5", "--gens", "(1 2 3 4 5)", "(1 2)"])
        self.assertEqual(code, 0)
        self.assertIn("|G| = 120", out)

    def test_json(self):
        import json
        code, out, _ = self.run_cli(["--preset", "A5", "--json"])
        self.assertEqual(code, 0)
        data = json.loads(out)
        self.assertEqual(data["order"], 60)

    def test_errors_exit_code_2(self):
        for argv in (["-n", "3", "--gens", "(1 2)(2 3)"],
                     ["-n", "3"], ["--gens", "(1 2)"],
                     ["--preset", "S3", "-n", "3", "--gens", "(1 2)"],
                     ["--preset", "Q9"]):
            with self.subTest(argv=argv):
                code, _, err = self.run_cli(argv)
                self.assertEqual(code, 2)
                self.assertIn("input error", err)


if __name__ == "__main__":
    unittest.main()
