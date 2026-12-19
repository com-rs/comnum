"""The Python API: docstring examples and their sections, conversions, closed forms on
scalars and arrays, errors, reproducibility, and the Monte Carlo runner of Python
trials."""

import doctest
import inspect
import math
import re
import tomllib

import numpy as np
import pytest
from conftest import ROOT

import comnum
from comnum import _comnum, sim

FLAGS = doctest.NORMALIZE_WHITESPACE


def run_doctests(obj, name, *, any_module=False):
    """Run the examples of an object and of its members (with `any_module`, the members
    of the extension, which `DocTestFinder` skips unless told not to check their
    module)."""
    finder = doctest.DocTestFinder(exclude_empty=True)
    runner = doctest.DocTestRunner(optionflags=FLAGS)
    kw = {"module": False} if any_module else {}
    tests = finder.find(obj, name, globs={}, **kw)
    for t in tests:
        runner.run(t)
    return tests, runner.summarize(verbose=False)


def extension_members():
    """The public functions and classes of the extension."""
    return [
        (n, getattr(_comnum, n))
        for n in sorted(dir(_comnum))
        if not n.startswith("_")
        and (inspect.isclass(getattr(_comnum, n)) or callable(getattr(_comnum, n)))
    ]


@pytest.mark.parametrize("name, obj", extension_members(), ids=[n for n, _ in extension_members()])
def test_extension_docstring_examples(name, obj):
    _, result = run_doctests(obj, name, any_module=True)
    assert result.failed == 0


@pytest.mark.parametrize(
    "module",
    [
        comnum,
        comnum.block,
        comnum.blocks,
        comnum.chain,
        comnum.plot,
        comnum.results,
        comnum.sim,
        comnum.spec,
    ],
    ids=lambda m: m.__name__,
)
def test_module_docstring_examples(module):
    tests, result = run_doctests(module, module.__name__)
    assert any(t.examples for t in tests), f"no examples in {module.__name__}"
    assert result.failed == 0


CORE = [
    comnum.awgn,
    comnum.awgn_ebn0,
    comnum.ber,
    comnum.bits,
    comnum.theory_ser,
    comnum.Interleaver.random,
    comnum.LdpcCode.peg,
    comnum.Results.series,
    comnum.Results.profile,
    comnum.Chain.profile,
    comnum.Chain.bind,
    *[
        getattr(comnum.PaprReduction, m)
        for m in (
            "clip",
            "clip_filter",
            "slm",
            "pts",
            "tone_reservation",
            "ace",
            "mu_law",
            "exponential",
        )
    ],
    *[
        getattr(comnum.Dpsk, m)
        for m in (
            "encode",
            "decode",
            "detect",
            "detect_coherent",
            "map_bits",
            "demap_bits",
            "demodulate_coherent",
        )
    ],
    *[
        getattr(c, m)
        for c in (
            comnum.ConvolutionalCode,
            comnum.TurboCode,
            comnum.LdpcCode,
            comnum.PolarCode,
            comnum.ReedSolomonCode,
            comnum.BchCode,
        )
        for m in ("encode", "decode")
    ],
]


@pytest.mark.parametrize("obj", CORE, ids=lambda o: o.__qualname__)
def test_core_functions_have_examples(obj):
    assert ">>>" in (obj.__doc__ or ""), f"{obj.__qualname__} has no example"


def public_routines():
    """Every public function and method of the package, with its qualified name."""
    seen = set()
    for name in comnum.__all__:
        obj = getattr(comnum, name)
        if inspect.ismodule(obj) or name == "__version__":
            continue
        if inspect.isclass(obj):
            for attr, member in vars(obj).items():
                if attr.startswith("_"):
                    continue
                if isinstance(member, staticmethod | classmethod):
                    member = member.__func__
                if callable(member) and not inspect.isclass(member):
                    key = f"{name}.{attr}"
                    if key not in seen:
                        seen.add(key)
                        yield key, member
        elif callable(obj):
            yield name, obj


def parameters(obj):
    try:
        sig = inspect.signature(obj)
    except (TypeError, ValueError):
        return None
    return [
        p.name
        for p in sig.parameters.values()
        if p.name not in ("self", "cls", "py") and p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)
    ]


@pytest.mark.parametrize(
    "name, obj", list(public_routines()), ids=[n for n, _ in public_routines()]
)
def test_every_public_routine_documents_its_arguments(name, obj):
    doc = obj.__doc__ or ""
    assert len(doc.strip()) > 20, f"{name} lacks a docstring"
    params = parameters(obj)
    if params:
        assert "Args:" in doc, f"{name} has no Args section"
        for p in params:
            assert re.search(rf"^\s+{p} \(", doc, re.M), f"{name}: argument {p} is not documented"


BINDINGS = ROOT / "bindings" / "comnum-py" / "src"
# binding files whose Raises: sections are still to be written (none)
RAISES_PENDING: set[str] = set()


def fallible_bindings(lines):
    """The Python routines of a binding file that return ``PyResult``: ``(name, doc
    lines)``, the doc of a fallible constructor being that of its class."""
    region, pymethods, docs, doc, attrs, out = None, False, {}, [], [], []
    i = 0
    while i < len(lines):
        line, s = lines[i], lines[i].strip()
        if s.startswith("///"):
            doc.append(line)
            i += 1
            continue
        pymethods = pymethods or s in ("#[pymethods]", "#[pyo3::pymethods]")
        if m := re.match(r"^impl (Py\w+) \{", line):
            region, pymethods = (m.group(1) if pymethods else None), False
        if line.startswith("wrapper_methods! {"):
            region = lines[i + 1].split()[0]
        if line.startswith("}"):
            region = None
        if (m := re.match(r"^pub struct (Py\w+)", line)) and doc:
            docs[m.group(1)] = doc
        if s.startswith("#["):
            attrs.append(s)
            depth = s.count("(") - s.count(")") + s.count("[") - s.count("]")
            while depth > 0:
                i += 1
                depth += (
                    lines[i].count("(")
                    - lines[i].count(")")
                    + lines[i].count("[")
                    - lines[i].count("]")
                )
            i += 1
            continue
        seen, attrs = " ".join(attrs), []
        if m := re.match(r"^(\s*)(?:pub(?:\(crate\))? )?fn (\w+)", line):
            sig, k = line, i
            while not sig.rstrip().endswith("{"):
                k += 1
                sig += lines[k]
            exposed = "#[pyfunction]" in seen or (region is not None and len(m.group(1)) == 4)
            skip = m.group(2).startswith("__") or "#[getter]" in seen or "#[setter]" in seen
            if exposed and not skip and "->" in sig and "PyResult" in sig.split("->")[-1]:
                if "#[new]" in seen:
                    out.append((f"{region} (constructor)", docs.get(region, [])))
                elif doc:
                    out.append((m.group(2), doc))
            doc, i = [], k + 1
            continue
        if s and not s.startswith("//"):
            doc = []
        i += 1
    return out


def test_every_fallible_binding_documents_its_exceptions():
    files = sorted(p for p in BINDINGS.rglob("*.rs") if p.name not in RAISES_PENDING)
    assert len(files) > 10
    missing = [
        f"{path.name}: {name}"
        for path in files
        for name, doc in fallible_bindings(path.read_text(encoding="utf-8").split("\n"))
        if not any(re.match(r"\s*///\s*Raises:", d) for d in doc)
    ]
    assert missing == [], f"no Raises: section in {missing}"


def test_every_public_class_is_documented():
    for name in comnum.__all__:
        obj = getattr(comnum, name)
        if inspect.isclass(obj):
            assert obj.__doc__ and len(obj.__doc__.strip()) > 20, f"{name} lacks a docstring"


def test_version():
    # the version of the crates (the extension is built with CARGO_PKG_VERSION)
    cargo = tomllib.loads((ROOT / "Cargo.toml").read_text(encoding="utf-8"))
    assert comnum.__version__ == cargo["workspace"]["package"]["version"]


def test_all_is_sorted_and_complete():
    assert comnum.__all__ == sorted(comnum.__all__)
    for name in comnum.__all__:
        assert hasattr(comnum, name)


def listed_in_the_docstring():
    """The names of the table *Contents* of the docstring of the package."""
    table = comnum.__doc__.split("Contents:")[1].split("Example:")[0]
    return re.findall(r":(?:class|func|mod):`(?:comnum\.)?(\w+)`", table)


def listed_in_the_api_reference():
    """The names of the API reference: its two parts, ``docs/python/api/functions.rst``
    and ``docs/python/api/blocks.rst`` (the chains and the runners, not the classes of
    :mod:`comnum.blocks` that its generated list by role holds)."""
    api = ROOT / "docs" / "python" / "api"
    text = (api / "functions.rst").read_text(encoding="utf-8")
    text += (api / "blocks.rst").read_text(encoding="utf-8").split(".. the blocks by role")[0]
    names = re.findall(r"^   ([A-Za-z_][A-Za-z0-9_]*)$", text, flags=re.M)
    return names + re.findall(r"^\.\. automodule:: comnum\.(\w+)$", text, flags=re.M)


def test_the_lists_of_names_agree():
    """The Python names are written by hand in four places: the imports from the
    extension and ``__all__`` (``python/comnum/__init__.py``), the table *Contents* of
    the docstring of the package and the API reference; the stub ``_comnum.pyi`` is
    generated from the extension (``tools/gen_stubs.py --check``). Every public name of
    the extension is exported, by ``comnum`` or by ``comnum.sim``, and the two tables list
    every exported name once, so that a new binding cannot be left unexported or
    undocumented."""
    exported = set(comnum.__all__) - {"__version__"}
    bound = {n for n in dir(_comnum) if not n.startswith("_")}
    assert sorted(bound - exported - set(sim.__all__)) == [], "bound but not exported"
    for listed, where in [
        (listed_in_the_docstring(), "the docstring of comnum"),
        (listed_in_the_api_reference(), "the API reference (docs/python/api)"),
    ]:
        assert sorted(exported - set(listed)) == [], f"exported but not in {where}"
        assert sorted(set(listed) - exported) == [], f"in {where} but not exported"
        assert len(listed) == len(set(listed)), f"listed twice in {where}"


# ---------------------------------------------------------------- reproducibility


def test_generator_matches_the_rust_reference_values():
    # xoshiro256** seeded by SplitMix64 from 0 (the value of the Rust unit test)
    assert comnum.Rng(0).next_u64() == 0x99EC5F36CB75F2B4


def test_streams_are_reproducible_and_distinct():
    a = comnum.Rng.stream(1, "exp", 2, 3).uniform(5)
    b = comnum.Rng.stream(1, "exp", 2, 3).uniform(5)
    np.testing.assert_array_equal(a, b)
    for other in [(2, "exp", 2, 3), (1, "other", 2, 3), (1, "exp", 1, 3), (1, "exp", 2, 4)]:
        assert not np.array_equal(a, comnum.Rng.stream(*other).uniform(5))


def test_functions_that_draw_advance_the_generator():
    rng = comnum.Rng(4)
    x = np.ones(8, dtype=complex)
    assert not np.array_equal(comnum.awgn(x, 0.0, rng), comnum.awgn(x, 0.0, rng))


# --------------------------------------------------------------------- conversions


def test_array_likes_are_converted():
    c = comnum.Constellation("qam", 4)
    assert c.map_bits([0, 1, 1, 0]).dtype == np.complex128
    np.testing.assert_allclose(comnum.pnorm([1.0, -1.0]), [1.0, -1.0])
    np.testing.assert_allclose(comnum.fir_filter([1.0], np.arange(4)), np.arange(4))
    # a strided view is copied, not misread
    x = np.arange(10, dtype=complex)[::2]
    np.testing.assert_allclose(comnum.pnorm(x), x / np.sqrt(np.mean(np.abs(x) ** 2)))


@pytest.mark.parametrize(
    "f, arg",
    [
        (lambda x: comnum.theory_ber(16, x), 8.0),
        (lambda x: comnum.theory_ser(4, x, "psk"), 6.0),
        (lambda x: comnum.theory_mi(4, x), 5.0),
        (lambda x: comnum.theory_gmi(4, x), 5.0),
        (lambda x: comnum.theory_ber_dpsk(4, x), 6.0),
        (lambda x: comnum.theory_ber_rayleigh_mrc(x, branches=2), 10.0),
        (lambda x: comnum.theory_papr_ccdf(64, x), 8.0),
        (lambda x: comnum.theory_rs_wer(255, 8, x), 1e-2),
        (lambda x: comnum.theory_rs_ser(255, 8, x), 1e-2),
        (lambda x: comnum.theory_rs_ber(255, 8, 8, x), 1e-2),
        (lambda x: comnum.theory_biawgn_capacity(x, 0.5), 1.0),
        (lambda x: comnum.theory_normal_approximation(128, 64, x), 2.0),
        (comnum.theory_shannon_limit_ebn0_db, 0.5),
        (comnum.qfunc, 1.0),
        (comnum.db2lin, 3.0),
        (comnum.lin2db, 2.0),
        (comnum.dbm2w, 0.0),
        (comnum.w2dbm, 1e-3),
        (comnum.theory_msk_psd, 0.1),
        (lambda x: comnum.theory_differential_phase_tail(math.pi / 4, x), 3.0),
    ],
)
def test_closed_forms_take_scalars_and_arrays(f, arg):
    scalar = f(arg)
    assert isinstance(scalar, float)
    assert f(np.float64(arg)) == scalar and f(np.asarray(arg)) == scalar
    grid = f([arg, arg])
    assert isinstance(grid, np.ndarray) and grid.shape == (2,) and grid[0] == scalar
    assert f(np.full((2, 3), arg)).shape == (2, 3)


@pytest.mark.parametrize("branches", [1, 2, 4])
def test_the_mrc_closed_form_is_bound(branches):
    # Proakis & Salehi, Digital Communications, 5th ed., eq. (13.4-15)
    for ebn0_db in (0.0, 10.0, 20.0):
        g = comnum.db2lin(ebn0_db)
        mu = math.sqrt(g / (1 + g))
        expected = ((1 - mu) / 2) ** branches * sum(
            math.comb(branches - 1 + k, k) * ((1 + mu) / 2) ** k for k in range(branches)
        )
        got = comnum.theory_ber_rayleigh_mrc(ebn0_db, branches=branches)
        assert got == pytest.approx(expected, rel=1e-12)
    with pytest.raises(ValueError, match="branch"):
        comnum.theory_ber_rayleigh_mrc(10.0, branches=0)


def test_one_estimate_has_one_shape():
    # frame_metrics, run_spec and ConditionResult.to_dict give an estimate the same keys
    spec = {
        "name": "shape",
        "link": [
            {"type": "source", "constellation": "QPSK", "n_symbols": 64},
            {"type": "awgn_ebn0", "ebn0_db": 4.0},
        ],
        "metrics": {"report": ["ber", "snr_db"]},
        "stop": {"max_trials": 2},
    }
    keys = {"value", "lo", "hi", "kind", "count", "total"}
    run = comnum.run_spec(spec)[0]["metrics"]
    f = comnum.Frame()
    rng = comnum.Rng(1)
    for block in spec["link"]:
        comnum.LinkBlock(block).apply(f, rng)
    frame = comnum.frame_metrics(f, spec["metrics"])
    assert set(run) == set(frame) == {"ber", "snr_db"}
    for name in run:
        assert set(run[name]) == set(frame[name]) == keys
        assert run[name]["kind"] == frame[name]["kind"]
    assert frame["ber"]["total"] == 128 and frame["snr_db"]["count"] == 1


def test_lists_are_arrays():
    assert isinstance(comnum.wdm_grid(3, 50e9), np.ndarray)
    taps = comnum.power_delay_profile("eva")
    assert taps.shape == (9, 2)
    assert comnum.rms_delay_spread(taps) == comnum.rms_delay_spread(taps.tolist())
    ch = comnum.TdlChannel(taps, 15.36e6)
    assert ch.delays.dtype == np.int64 and isinstance(ch.powers, np.ndarray)
    assert comnum.Ofdm(64, 48).bins.dtype == np.int64
    assert comnum.PolarCode(64, 32).info_positions.dtype == np.int64
    assert comnum.ResourceGrid(12, 4).pilot_positions().shape[1] == 2


def test_interleavers_keep_the_dtype():
    il = comnum.Interleaver.random(16, seed=3)
    for x in (comnum.bits(16, comnum.Rng(1)), np.linspace(-1, 1, 16), np.exp(1j * np.arange(16))):
        y = il.interleave(x)
        assert y.dtype == x.dtype
        np.testing.assert_array_equal(y, x[il.perm])
        np.testing.assert_array_equal(il.deinterleave(y), x)
    with pytest.raises(ValueError, match="block"):
        il.interleave(np.ones(15))


def test_constellation_object():
    c = comnum.Constellation("psk", 8)
    assert (c.kind, c.order, c.bits_per_symbol, len(c)) == ("psk", 8, 3, 8)
    assert "psk" in repr(c)
    s = c.scaled(2.0)
    assert s.energy == pytest.approx(4.0)
    custom = comnum.Constellation.from_points([1, -1, 1j, -1j])
    assert custom.kind == "custom"
    idx = custom.decide([0.9, -0.1j - 1, 0.1 + 1.2j])
    assert idx.tolist() == [0, 1, 2]
    np.testing.assert_allclose(custom.project([0.9]), [1.0])
    q = comnum.Constellation.from_name("16-QAM")
    np.testing.assert_array_equal(q.points, comnum.Constellation("qam", 16).points)
    assert comnum.Constellation.from_name("qpsk").order == 4
    with pytest.raises(ValueError):
        comnum.Constellation.from_name("sixteen")


def test_fiber_parameters_are_mutable_and_derived_quantities_follow():
    f = comnum.FiberParams()
    assert f.n_spans == 1 and f.total_km == 80.0
    f.n_spans = 5
    f.span_km = 100.0
    assert f.total_km == 500.0
    assert f.span_gain_db == pytest.approx(20.0)
    assert "n_spans=5" in repr(f)


def test_equalizer_accepts_one_mode_and_schedules():
    rng = comnum.Rng(1)
    c = comnum.Constellation("qam", 4).normalized()
    _, s = comnum.symbols(c, 3000, rng)
    x = comnum.upsample(s, 2)
    x = x + 0.3 * np.roll(x, 2)
    out, taps, err = comnum.adaptive_equalizer(
        x, c, algorithm=[("cma", 1000), ("dd-lms", 0)], n_taps=11, sps=2, mu=5e-3
    )
    assert out.shape == (1, 3000) and taps.shape == (1, 11) and err.shape == (1, 3000)
    assert np.mean(err[0, -500:]) < 0.05


# ------------------------------------------------------------------------ errors


INVALID = {
    "max_time_inf": ("max_time", lambda: comnum.sim.Stop.max_time(float("inf"))),
    "max_time_nan": ("max_time", lambda: comnum.sim.Stop.max_time(float("nan"))),
    "max_time_negative": ("max_time", lambda: comnum.sim.Stop.max_time(-1.0)),
    "qam_order": ("power of two", lambda: comnum.Constellation("qam", 12)),
    "constellation_kind": (None, lambda: comnum.Constellation("bogus", 4)),
    "bits_not_binary": ("bits", lambda: comnum.Constellation("qam", 4).map_bits([0, 2, 1, 0])),
    "pulse_kind": (None, lambda: comnum.pulse_shape("sinc", 2)),
    "ber_lengths": (None, lambda: comnum.ber([0, 1], [0, 1, 1])),
    "edfa_noise_figure": (
        None,
        lambda: comnum.Edfa(gain_db=10.0, nf_db=2.0).apply(np.ones(4), 1e9, comnum.Rng(0)),
    ),
    # an EDFA amplifies its C or L band only (ADR 0018)
    "edfa_out_of_band": (
        "1310.0 nm",
        lambda: comnum.Edfa(gain_db=10.0, fc_hz=299_792_458.0 / 1310e-9).apply(
            np.ones(4), 1e9, comnum.Rng(0)
        ),
    ),
    "edfa_band": ("C or L", lambda: comnum.Edfa(band="O")),
    "equalizer_shape": (
        "2-D",
        lambda: comnum.adaptive_equalizer(np.ones((2, 2, 2)), comnum.Constellation("qam", 4)),
    ),
    "ddpll_pilots": (
        "pilot",
        lambda: comnum.ddpll(np.ones(4), comnum.Constellation("qam", 4), pilot_indices=[0]),
    ),
    "cubic_length": ("4 samples", lambda: comnum.lagrange_cubic([1, 2, 3], 0.0)),
    "manakov_pmd_rng": ("rng", lambda: comnum.ManakovPmd(comnum.FiberParams(), pmd_ps_sqrt_km=0.1)),
    "bits_negative": ("non-negative", lambda: comnum.bits(-1, comnum.Rng(0))),
    # aborted the process on the allocation of 2^40 words
    "gray_code_size": ("at most 24", lambda: comnum.gray_code(40)),
}


@pytest.mark.parametrize(("match", "call"), INVALID.values(), ids=INVALID.keys())
def test_invalid_parameters_raise_value_errors(match, call):
    with pytest.raises(ValueError, match=match):
        call()


def test_negative_counts_are_value_errors_and_wrong_types_type_errors():
    rng = comnum.Rng(0)
    for call in (
        lambda: comnum.Scrambler(7).sequence(-1),
        lambda: comnum.GammaGamma(2.0, 1.5).draw(-1, rng),
        lambda: comnum.PointingError(0.1, 0.05, 0.02).draw(-1, rng),
        lambda: comnum.Fso(1.0).gains(-1, rng),
        lambda: comnum.Interleaver.random(-4),
        lambda: comnum.wdm_grid(-3, 50e9),
        lambda: comnum.chebyshev_window(-1, 40.0),
        lambda: comnum.moving_average(np.ones(4), -2),
    ):
        with pytest.raises(ValueError, match="non-negative"):
            call()
    with pytest.raises(TypeError, match="puncturing pattern"):
        comnum.ConvolutionalCode(100, puncture=3.5)
    with pytest.raises(ValueError, match="puncturing pattern"):
        comnum.ConvolutionalCode(100, puncture=[[1, -1]])
    with pytest.raises(TypeError, match="qpp"):
        comnum.TurboCode(40, qpp=1.5)
    # a name is checked when it is assigned, not when it is used
    pd = comnum.Photodiode()
    with pytest.raises(ValueError, match="filter"):
        pd.filter_kind = "gaus"
    assert pd.filter_kind == "rect"


def test_every_class_has_a_repr_and_the_values_pickle():
    import copy
    import pickle

    classes = [getattr(_comnum, n) for n in dir(_comnum) if inspect.isclass(getattr(_comnum, n))]
    assert [c.__name__ for c in classes if c.__repr__ is object.__repr__] == []
    rng = comnum.Rng(3)
    rng.uniform(2)
    for clone in (pickle.loads(pickle.dumps(rng)), copy.deepcopy(rng), copy.copy(rng)):
        assert np.array_equal(clone.uniform(4), copy.copy(rng).uniform(4))
    values = (
        comnum.FiberParams(n_spans=3, span_km=50.0),
        comnum.Edfa(gain_db=15.0, fc_hz=190e12, band="L"),
        comnum.Photodiode(filter_kind="gauss", ideal=True),
        comnum.PinFetReceiver.komine2004(),
        comnum.DirectDetectionReceiver(apd_gain=10.0, ionization_ratio=0.3),
        comnum.GammaGamma(2.0, 1.5),
        comnum.PointingError(0.1, 0.05, 0.02),
    )
    for v in values:
        assert repr(pickle.loads(pickle.dumps(v))) == repr(v)
    f = comnum.Frame()
    assert repr(copy.copy(f)) == repr(f)


def test_tuning_parameters_are_keyword_only():
    with pytest.raises(TypeError):
        comnum.pulse_shape("rrc", 4, 1025)
    with pytest.raises(TypeError):
        comnum.mimo_channel(2, 2, comnum.Rng(0), 0.5)
    with pytest.raises(TypeError):
        comnum.CdlChannel("CDL-A", 1e-7, 1e6, 2, 2)


# the defaults of the functions are those of the blocks of the registry


def test_pulse_shape_defaults_are_those_of_the_block():
    p = comnum.spec_blocks()["pulse_shape"]["params"]
    h = comnum.pulse_shape("rrc", 2)
    assert h.size == int(p["n_taps"]["default"])
    np.testing.assert_array_equal(
        h, comnum.pulse_shape("rrc", 2, rolloff=float(p["rolloff"]["default"]))
    )


def test_kbest_keeps_the_paths_of_the_mimo_rx_block():
    rng = comnum.Rng(5)
    c = comnum.Constellation("qam", 16).normalized()
    h4 = comnum.mimo_channels(50, 4, 4, rng)
    y = (
        np.einsum("nij,jn->in", h4, c.points[rng.integers(16, 200).reshape(50, 4).T])
        + 0.3 * rng.complex_noise(200).reshape(50, 4).T
    )
    k = int(comnum.spec_blocks()["mimo_rx"]["params"]["k"]["default"])
    np.testing.assert_array_equal(
        comnum.mimo_detect(h4, y, c, 0.09, "kbest"),
        comnum.mimo_detect(h4, y, c, 0.09, "kbest", k=k),
    )


def test_fourth_power_foe_is_refined_by_default():
    rng = comnum.Rng(5)
    c = comnum.Constellation("qam", 16).normalized()
    x = np.exp(2j * np.pi * 0.01 * np.arange(1024)) * c.points[rng.integers(16, 1024)]
    assert comnum.fourth_power_foe(x, 1.0)[1] == comnum.fourth_power_foe(x, 1.0, refined=True)[1]


def test_backpropagation_takes_one_step_per_span_by_default():
    link = comnum.Ssfm(comnum.FiberParams(), step_km=10.0, amplification="ideal")
    z = 1e-2 * np.exp(1j * np.arange(64))
    np.testing.assert_array_equal(
        link.backpropagate(z, 32e9), link.backpropagate(z, 32e9, steps_per_span=1)
    )


def test_sigmf_recordings_are_complex_doubles_by_default(tmp_path):
    z = 1e-2 * np.exp(1j * np.arange(64))
    comnum.write_sigmf(tmp_path / "x", z, 1e6)
    assert comnum.read_sigmf(tmp_path / "x")[2]["global"]["core:datatype"] == "cf64_le"


# ------------------------------------------------------------- Python Monte Carlo


def bernoulli(cond, rng, rec):
    p = cond["p"]
    rec.errors("rate", int((rng.uniform(100) < p).sum()), 100)
    rec.value("draw", rng.gaussian(1)[0])


def test_python_runner_is_independent_of_the_batch_size():
    conds = sim.grid(p=[0.05, 0.5])
    a = sim.run(bernoulli, conds, name="b", seed=3, batch=7, stop=sim.Stop.max_trials(70))
    b = sim.run(bernoulli, conds, name="b", seed=3, batch=70, stop=sim.Stop.max_trials(70))
    for x, y in zip(a, b, strict=True):
        assert x.metrics["rate"] == y.metrics["rate"]
        assert x.metrics["draw"].value == pytest.approx(y.metrics["draw"].value, abs=1e-12)


def test_python_stopping_rules():
    rule = sim.Stop.min_errors("rate", 50) | sim.Stop.max_trials(1000)
    res = sim.run(bernoulli, sim.grid(p=[0.1, 1e-9]), name="b", batch=2, stop=rule)
    assert res[0].metrics["rate"].count >= 50 and res[0].trials < 20
    assert res[1].trials == 1000
    with pytest.raises(ValueError, match="forever"):
        sim.run(bernoulli, sim.grid(p=[0.1]), name="b", stop=sim.Stop.min_errors("rate", 1))
    rule = sim.Stop.precision("draw", 0.5) & sim.Stop.min_trials(4) | sim.Stop.max_trials(10_000)
    res = sim.run(
        lambda c, r, rec: rec.value("draw", 1.0 + r.gaussian(1)[0]),
        [{}],
        name="m",
        batch=1,
        stop=rule,
    )
    assert res[0].trials >= 4 and res[0].metrics["draw"].relative_precision() <= 0.5


def test_stop_mappings_are_parsed_by_the_rust_runner():
    # min_trials alone caps the trials (the rule of the specifications)
    assert sim.Stop.from_spec({"min_trials": 50}) == sim.Stop.max_trials(50)
    assert repr(sim.Stop.from_spec({})) == "max_trials(100)"
    rule = sim.Stop.from_spec({"min_errors": {"ber": 10}, "min_trials": 5, "max_trials": 9})
    assert repr(rule) == "((errors(ber) ≥ 10 and min_trials(5)) or max_trials(9))"
    res = sim.run(bernoulli, [{"p": 0.5}], name="s", batch=1, stop={"min_trials": 3})
    assert res[0].trials == 3


def test_python_statistics_are_the_rust_ones():
    rate = sim.ErrorRate(0, 1000)
    lo, hi = rate.interval(0.95)
    assert lo == 0.0 and hi == pytest.approx(3.83e-3, rel=1e-2)  # the rule of three, about
    m = sim.Mean()
    m.add(1.0)
    assert m.interval() == (-math.inf, math.inf)
    for x in [2.0, 3.0]:
        m.add(x)
    assert m.value == 2.0 and m.std == 1.0
    a, b = sim.Mean(), sim.Mean()
    for x in [1.0, 5.0]:
        a.add(x)
    for x in [2.0, 7.0, 9.0]:
        b.add(x)
    a.merge(b)
    assert a.value == pytest.approx(4.8) and a.std == pytest.approx(np.std([1, 5, 2, 7, 9], ddof=1))
    assert sim.z_score(0.95) == pytest.approx(1.959964, abs=1e-6)


def test_the_intervals_of_a_proportion_follow_brown_cai_dasgupta():
    # Table 1 and Table 5 of Brown, Cai & DasGupta (Statistical Science 16(2), 2001)
    assert sim.interval_coverage("wald", 10, 0.5) == pytest.approx(0.891, abs=5e-4)
    lo, hi = sim.ErrorRate(3, 7).interval(method="jeffreys")
    assert (lo, hi) == pytest.approx((0.139, 0.766), abs=1e-3)
    rate = sim.ErrorRate(4, 30)
    assert rate.interval() == rate.interval(method="wilson")
    cl, ch = rate.interval(method="clopper-pearson")
    jl, jh = rate.interval(method="jeffreys")
    assert cl < jl and jh < ch
    # the Wald interval of zero errors is a point and leaves p out
    assert sim.ErrorRate(0, 20).interval(method="wald") == (0.0, 0.0)
    assert sim.interval_coverage("clopper_pearson", 20, 0.03) >= 0.95
    assert sim.interval_length("wilson", 25, 0.5) > sim.interval_length("wilson", 100, 0.5)
    with pytest.raises(ValueError, match="unknown binomial interval"):
        rate.interval(method="exact")
    with pytest.raises(ValueError, match="confidence"):
        sim.interval_coverage("wald", 10, 0.5, confidence=1.0)
    with pytest.raises(ValueError, match="probability"):
        sim.interval_length("wald", 10, 1.5)


def test_the_equalizer_takes_a_update_rule():
    c = comnum.Constellation("qam", 4).normalized()
    x = np.exp(1j * 0.7 * np.arange(2000))[None, :]
    sym, _, _ = comnum.adaptive_equalizer(x, c, n_taps=5, sps=1, mu=1e-3, update_rule="sign")
    assert abs(abs(sym[0, -1]) - 1.0) < 0.05
    with pytest.raises(ValueError, match="update rule"):
        comnum.adaptive_equalizer(x, c, n_taps=5, sps=1, update_rule="rls")


def test_python_runner_writes_the_reports_and_reports_failures(tmp_path):
    path = tmp_path / "out" / "r.csv"
    sim.run(
        bernoulli,
        sim.grid(p=[0.2, 0.4]),
        name="b",
        stop=sim.Stop.max_trials(8),
        batch=4,
        csv_path=path,
        json_path=tmp_path / "r.json",
    )
    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines[0].startswith(
        "index,p,status,trials,wall_s,draw,draw_lo,draw_hi,draw_count,draw_total,rate"
    )
    assert len(lines) == 3
    assert '"scenario": "b"' in (tmp_path / "r.json").read_text(encoding="utf-8")

    def failing(cond, rng, rec):
        raise ArithmeticError("diverged")

    with pytest.raises(ArithmeticError, match="diverged") as e:
        sim.run(failing, sim.grid(p=[0.3]), name="f")
    assert e.value.__notes__ == ["trial 0 of (p=0.3) failed"]

    def bad_setup(cond):
        raise KeyError("missing")

    with pytest.raises(KeyError) as e:
        sim.run(bernoulli, sim.grid(p=[0.3]), name="f", setup=bad_setup)
    assert e.value.__notes__ == ["setup of (p=0.3) failed"]


def test_python_runner_with_setup_and_record_type_checks():
    seen = []

    def setup(cond):
        seen.append(cond["m"])
        return comnum.Constellation("qam", cond["m"]).normalized()

    def trial(cond, rng, rec, c):
        b = comnum.bits(c.bits_per_symbol * 200, rng)
        y = comnum.awgn_ebn0(c.map_bits(b), 12.0, c.bits_per_symbol, rng)
        rec.errors("ber", int((c.demap_bits(y) != b).sum()), b.size)

    res = sim.run(
        trial, sim.grid(m=[4, 16]), name="qam", setup=setup, stop=sim.Stop.max_trials(10), batch=5
    )
    assert seen == [4, 16] and all(r.status == "completed" for r in res)
    assert res[1].condition == {"m": 16} and res[1].to_dict()["metrics"]["ber"]["kind"] == "rate"
    rec = sim.Record()
    rec.errors("x", 1, 2)
    with pytest.raises(TypeError):
        rec.value("x", 1.0)


def test_conditions_keep_their_python_values():
    marker = object()

    def trial(cond, rng, rec):
        assert cond["obj"] is marker
        rec.value("one", 1.0)

    res = sim.run(
        trial, [{"obj": marker}, {"obj": marker, "x": 2}], name="o", stop={"max_trials": 1}
    )
    assert res[0].condition["obj"] is marker and res[1].index == 1


def test_the_tolerance_is_the_rule_of_comnum_verify():
    t = comnum.Tolerance(factor=1.6)
    assert t.accepts(0.30, 0.26) and not t.accepts(0.5, 0.26) and t.is_set
    assert comnum.Tolerance(rtol=0.05).accepts([1.0, 2.05], [1.0, 2.0])
    assert comnum.Tolerance(atol=0.1).accepts([1.05, 0.95], 1.0)
    assert not comnum.Tolerance().is_set and not comnum.Tolerance().accepts(1.0, 1.0)
    with pytest.raises(ValueError, match="expected values"):
        comnum.Tolerance(atol=0.1).accepts([1.0, 2.0, 3.0], [1.0, 2.0])


def test_the_continuous_time_pulses():
    t = np.linspace(-8, 8, 4001)
    h = comnum.rrc_taps(t, 0.3)
    # unit energy, and the raised cosine is Nyquist
    assert float(np.sum(h**2) * (t[1] - t[0])) == pytest.approx(1.0, abs=2e-3)
    np.testing.assert_allclose(comnum.rc_taps(np.arange(1.0, 6.0), 0.25), 0.0, atol=1e-12)
    # the period scales the time axis
    np.testing.assert_allclose(comnum.rrc_taps(2 * t, 0.3, ts=2.0), h / 2.0)


def test_frame_sync_finds_the_delay_and_the_rotation_on_a_preamble():
    c = comnum.Constellation("qam", 4).normalized()
    rng = comnum.Rng(8)
    _, x = comnum.symbols(c, 200, rng)
    _, junk = comnum.symbols(c, 37, rng)
    z = np.concatenate([junk, x]) * np.exp(1j * (np.pi / 2 + 0.1)) + rng.complex_noise(237, 0.05)
    delay, rotation, quality = comnum.frame_sync(z, x, max_delay=60, stop=32)
    assert delay == 37 and quality > 0.9
    # the rotation is the nearest multiple of 90 degrees, or the exact phase
    assert rotation == pytest.approx(-1j, abs=1e-9)
    _, exact, _ = comnum.frame_sync(z, x, max_delay=60, stop=32, symmetry=None)
    assert np.angle(exact) == pytest.approx(-(np.pi / 2 + 0.1), abs=0.1)
    with pytest.raises(ValueError, match="reference"):
        comnum.frame_sync(z, x, max_delay=60, stop=500)


def test_power_and_the_amplitude_decibels():
    assert comnum.power([1.0, 1j, -1.0, 2.0]) == 1.75
    assert comnum.power([]) == 0.0
    assert comnum.amp2db(10.0) == 20.0 and comnum.db2amp(20.0) == 10.0
    x = np.array([0.5, 1.0, 4.0])
    np.testing.assert_allclose(comnum.db2amp(comnum.amp2db(x)), x)
    np.testing.assert_allclose(comnum.amp2db(x), comnum.lin2db(x**2))
    c = comnum.Constellation("qam", 16)
    assert c.min_distance == 2.0 and c.normalized().min_distance ** 2 == pytest.approx(0.4)


def _dcf_module(pump_mw, edfa_nf_db=None):
    """The DCF module of Bromage 2004: 5 km, C_R = 3.2 /(W km) (a flat table at 80 µm²),
    0.4 dB/km at the signal and 0.7 at the pump, one counter-pump at 1450 nm."""
    module = {
        "span_km": 5.0,
        "alpha_db_km": 0.4,
        "d_ps_nm_km": 0.0,
        "gamma_w_km": 0.0,
        "raman": {
            "pumps": [
                {
                    "wavelength_nm": 1450,
                    "power_mw": pump_mw,
                    "direction": "counter",
                    "alpha_db_km": 0.7,
                }
            ],
            "gain": {
                "offsets_thz": [0.0, 40.0],
                "gain_m_w": [2.56e-13, 2.56e-13],
                "reference_thz": 206.75,
            },
            "aeff_um2": 80.0,
            "isrs": False,
        },
    }
    if edfa_nf_db is not None:
        module["edfa_nf_db"] = edfa_nf_db
    return {"raman": module}


def test_a_lumped_raman_module_is_an_amplification_of_the_links_and_of_the_gn_model():
    fiber = comnum.FiberParams(span_km=80.0, gamma_w_km=0.0, d_ps_nm_km=0.0)
    # Bromage 2004, eq. (3): 250 mW give 10 dB of net gain on a weak signal
    p = comnum.raman_profile(
        comnum.FiberParams(span_km=5.0, alpha_db_km=0.4),
        [0.0],
        -60.0,
        _dcf_module(250)["raman"]["raman"],
    )
    assert abs(p["net_gain_db"][0] - 9.93) < 0.05
    # the hybrid module restores the launch power of a tone through a lossy span
    link = comnum.Ssfm(
        fiber, step_km=10.0, amplification=_dcf_module(250, edfa_nf_db=4.5), check_sampling=False
    )
    assert "amplification='raman'" in repr(link)
    x = 1e-2 * np.exp(2j * np.pi * np.arange(1024) / 64)
    y = link.propagate(x, 32e9)
    assert abs(np.mean(np.abs(y) ** 2) / np.mean(np.abs(x) ** 2) - 1) < 1e-6
    # the module alone: the span loses 16 dB, the module gains 9.93 dB
    alone = comnum.Ssfm(fiber, step_km=10.0, amplification=_dcf_module(250), check_sampling=False)
    g = 10 * np.log10(np.mean(np.abs(alone.propagate(x, 32e9)) ** 2) / np.mean(np.abs(x) ** 2))
    assert abs(g - (9.93 - 16.0)) < 0.1
    # the GN model needs the EDFA of the module, and counts its noise
    grid = comnum.wdm_grid(3, 50e9)
    with pytest.raises(ValueError):
        comnum.gn_model(fiber, grid, -20.0, 32e9, amplification=_dcf_module(250))
    hybrid = comnum.gn_model(
        fiber, grid, -20.0, 32e9, amplification=_dcf_module(250, edfa_nf_db=4.5)
    )
    edfa = comnum.gn_model(fiber, grid, -20.0, 32e9)
    assert hybrid["ase_psd"] > 0 and hybrid["snr_db"] < edfa["snr_db"] + 3
    with pytest.raises(ValueError):
        comnum.gn_model(fiber, grid, -20.0, 32e9, amplification="ideal")
    with pytest.raises(ValueError):
        comnum.Ssfm(fiber, amplification="raman")


def test_raman_profile_gives_the_metrics_of_itu_t_g665():
    """ITU-T G.665 (11/2025), clause 6.3 and 3.2.5.3: the on-off gain against the pumps off
    and the effective noise figure of the equivalent amplifier; equal to Bromage's for one
    channel, apart by the inter-channel Raman tilt over a comb."""
    raman = {
        "pumps": [{"wavelength_nm": 1450, "power_mw": 400, "direction": "counter"}],
        "rayleigh_db_km": -40.0,
    }
    one = comnum.raman_profile(comnum.FiberParams(span_km=100), [0.0], -3.0, raman)
    assert abs(one["on_off_gain_g665_db"][0] - one["on_off_gain_db"][0]) < 1e-9
    assert (
        abs(one["effective_noise_figure_g665_db"][0] - one["effective_noise_figure_db"][0]) < 1e-9
    )
    assert abs(one["mpi_db"][0] - 10 * np.log10(one["double_rayleigh"][0])) < 1e-9
    comb = comnum.raman_profile(
        comnum.FiberParams(span_km=100), comnum.wdm_grid(41, 250e9), 0.0, raman
    )
    off = comnum.raman_profile(
        comnum.FiberParams(span_km=100), comnum.wdm_grid(41, 250e9), 0.0, {"pumps": []}
    )
    np.testing.assert_allclose(
        comb["on_off_gain_g665_db"], comb["net_gain_db"] - off["net_gain_db"], atol=1e-9
    )
    assert np.ptp(off["net_gain_db"]) > 0.5
    assert abs(comb["on_off_gain_g665_db"][0] - comb["on_off_gain_db"][0]) > 0.1
    assert np.isneginf(off["mpi_db"]).all()


def test_raman_rin_transfer_limits_are_those_of_bromage_2004_fig_16():
    """Bromage 2004, Sec. V-E: 100 km of NZDF pumped at 1450 nm with 10 dB of on-off gain,
    corner frequencies of 1 kHz counter-pumped and 40 MHz co-pumped; 7.2 dB at zero
    frequency in both directions."""
    f = np.concatenate([[0.0], np.logspace(2, 9, 15)])
    co = comnum.raman_rin_transfer(
        f, "co", 10.0, 100.0, 0.25, d_ps_nm_km=4.5, slope_ps_nm2_km=0.045
    )
    counter = comnum.raman_rin_transfer(f, "counter", 10.0, 100.0, 0.25)
    assert abs(co["dc_db"] - 20 * np.log10(np.log(10))) < 1e-9
    assert abs(co["transfer_db"][0] - 7.24) < 0.01 and abs(counter["transfer_db"][0] - 7.24) < 0.01
    assert abs(co["corner_hz"] / 40e6 - 1) < 0.05 and abs(counter["corner_hz"] / 1e3 - 1) < 0.1
    assert abs(co["corner_measured_hz"] / co["corner_hz"] - 1) < 0.01
    assert np.all(counter["transfer_db"][f > 1e4] < co["transfer_db"][f > 1e4] - 20)
    with pytest.raises(ValueError):
        comnum.raman_rin_transfer(f, "sideways", 10.0, 100.0, 0.25)
    with pytest.raises(ValueError):
        comnum.raman_rin_transfer(f, "co", 10.0, 0.0, 0.25)
