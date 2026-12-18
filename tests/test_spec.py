"""Declarative campaigns from Python: the specifications of ``specs/``."""

import warnings

import pytest
from conftest import SPECS

import comnum


def test_a_specification_as_text_dict_and_file_gives_the_same_results(tmp_path):
    text = """
name: forms
seed: 4
grid: {ebn0_db: [3, 6]}
link:
  - {type: source, constellation: 16-QAM, n_symbols: 1000}
  - {type: awgn_ebn0, ebn0_db: $ebn0_db}
metrics: {report: [ber, snr_db]}
stop: {max_trials: 32}
"""
    as_dict = {
        "name": "forms",
        "seed": 4,
        "grid": {"ebn0_db": [3, 6]},
        "link": [
            {"type": "source", "constellation": "16-QAM", "n_symbols": 1000},
            {"type": "awgn_ebn0", "ebn0_db": "$ebn0_db"},
        ],
        "metrics": {"report": ["ber", "snr_db"]},
        "stop": {"max_trials": 32},
    }
    path = tmp_path / "forms.yaml"
    path.write_text(text, encoding="utf-8")
    results = [comnum.run_spec(s) for s in (text, as_dict, path, str(path))]
    for r in results[1:]:
        assert [c["metrics"] for c in r] == [c["metrics"] for c in results[0]]
    r = results[0]
    assert [c["condition"] for c in r] == [{"ebn0_db": 3}, {"ebn0_db": 6}]
    ber = r[1]["metrics"]["ber"]
    assert ber["kind"] == "rate" and ber["lo"] <= comnum.theory_ber(16, 6, "qam") <= ber["hi"]


def test_results_do_not_depend_on_the_threads():
    spec = SPECS / "qam_awgn.yaml"
    a = comnum.run_spec(spec, threads=1, fast_dev_run=True)
    b = comnum.run_spec(spec, threads=4, fast_dev_run=True)
    assert [c["metrics"] for c in a] == [c["metrics"] for c in b]


def test_reports_are_written(tmp_path):
    comnum.run_spec(
        SPECS / "qam_awgn.yaml",
        fast_dev_run=True,
        csv_path=tmp_path / "r.csv",
        json_path=tmp_path / "r.json",
    )
    assert (tmp_path / "r.csv").read_text(encoding="utf-8").startswith("index,m,ebn0_db,status")
    assert '"scenario": "qam_awgn"' in (tmp_path / "r.json").read_text(encoding="utf-8")


def test_conditions_and_blocks():
    conds = comnum.spec_conditions(SPECS / "ssfm_dbp.yaml")
    assert len(conds) == 4 * 7
    assert conds[0] == {"receiver": "cdc", "steps": 1, "nonlinear": False, "power_dbm": -4}
    blocks = comnum.spec_blocks()
    assert "awgn" in blocks and "snr_db" in blocks["awgn"]["params"]


def test_invalid_specifications_raise_value_errors():
    with pytest.raises(ValueError, match="unknown block"):
        comnum.run_spec({"name": "x", "link": [{"type": "source"}, {"type": "awgnn"}]})
    with pytest.raises(ValueError, match="snr"):
        comnum.run_spec("name: x\nlink: [source, {type: awgn, snr: 3}]")
    with pytest.raises(ValueError, match="1 sample per symbol"):
        comnum.run_spec(
            "name: x\nlink: [source, {type: pulse_shape, sps: 2}]\nstop: {max_trials: 1}"
        )


# --- spec.load and the variables are those of the Rust parser ------------------------


def test_a_misspelt_path_is_an_error_not_a_specification():
    for p in ["specs/no_such_spec.yaml", "no_such_spec"]:
        with pytest.raises(FileNotFoundError, match="no_such_spec"):
            comnum.spec.load(p)
        with pytest.raises(FileNotFoundError):
            comnum.Chain.from_spec(p)
    with pytest.raises(ValueError, match="link"):
        comnum.spec.load({"name": "x", "link": []})
    path = SPECS / "qam_awgn.yaml"
    assert comnum.spec.load(path) == comnum.spec.load(path.read_text(encoding="utf-8"))


def test_the_relative_paths_of_a_file_are_relative_to_its_directory(tmp_path, monkeypatch):
    # capture_16qam.yaml reads ../examples/data/…, relative to specs/, from any working directory
    monkeypatch.chdir(tmp_path)
    chain = comnum.Chain.from_spec(SPECS / "capture_16qam.yaml")
    assert chain.base_dir == SPECS
    frame = chain(None, comnum.Rng(1))  # the blocks bound one by one
    assert frame.samples.size > 0
    stop = {"max_trials": 8}
    res = chain.run(stop=stop)  # the Rust runner
    ref = comnum.run_spec(chain.to_spec(stop=stop), base_dir=SPECS)
    assert [r["metrics"] for r in res] == [r["metrics"] for r in ref]
    with pytest.raises(OSError):
        comnum.run_spec(chain.to_spec(stop=stop))  # ../examples/data/ from tmp_path


def test_variables_inside_strings_are_substituted_on_both_runners():
    spec = {
        "name": "interpolation",
        "grid": {"m": [4, 16]},
        "link": [
            {"type": "source", "constellation": "${m}-QAM", "n_symbols": 400},
            {"type": "awgn", "snr_db": 30},
        ],
        "metrics": {"report": ["ser"]},
        "stop": {"max_trials": 4},
    }
    chain = comnum.Chain.from_spec(spec)
    assert chain["source"].params["constellation"] == "${m}-QAM"
    assert chain({"m": 16}, comnum.Rng(0)).constellation.order == 16
    python = chain.run(stop=comnum.sim.Stop.max_trials(4))  # the Python runner
    rust = comnum.run_spec(spec)
    assert [r["metrics"]["ser"]["count"] for r in python] == [
        r["metrics"]["ser"]["count"] for r in rust
    ]
    # whole variables keep their type, dotted names are variables, $$ is a dollar
    blocks, _ = comnum.spec.chain_blocks(
        {"link": [{"type": "x", "a": "${snr_db}", "b": "$fiber.span_km", "c": "$$5"}]}
    )
    p = blocks["x"].params
    assert (p["a"], p["b"], p["c"]) == (comnum.var("snr_db"), comnum.var("fiber.span_km"), "$$5")
    assert comnum.block._resolve(p["c"], {}) == "$5"
    with pytest.raises(ValueError, match="unknown variable"):
        comnum.block._resolve("${a}_${b}", {"a": 1})


# --- the gallery "Along the chain": one Python script per tutorial specification -----

CHAINS = SPECS.parent / "docs" / "python" / "chains"


def _tutorials() -> list[str]:
    return sorted(p.stem for p in (SPECS / "tutorial").glob("*.yaml"))


@pytest.mark.parametrize("stem", _tutorials())
def test_every_tutorial_specification_and_its_script_name_each_other(stem):
    script = CHAINS / f"plot_{stem}.py"
    assert script.exists(), f"specs/tutorial/{stem}.yaml has no script {script.name}"
    spec = (SPECS / "tutorial" / f"{stem}.yaml").read_text(encoding="utf-8")
    assert f"# Python: https://com-rs.github.io/comnum/auto_chains/plot_{stem}.html" in spec
    assert f'"{stem}.yaml"' in script.read_text(encoding="utf-8")


@pytest.mark.parametrize("script", sorted(CHAINS.glob("plot_*.py")), ids=lambda p: p.stem)
def test_the_scripts_of_the_chains_give_the_numbers_of_their_specifications(script):
    """Every script of docs/python/chains runs, and its last section asserts that it
    finds the numbers of its specification (``comnum.run_spec``)."""
    runpy = pytest.importorskip("runpy")
    plt = pytest.importorskip("matplotlib.pyplot")
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*non-interactive.*")  # plt.show() on Agg
        runpy.run_path(str(script), run_name="__main__")
    plt.close("all")
