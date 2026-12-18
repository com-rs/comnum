# comnum playground

A static web page where a comnum specification (the YAML format of `comnum-spec`, run
by `comnum run` and `comnum.run_spec`) is edited in a code editor and run in the
browser: the Rust engine compiled to WebAssembly, the curves plotted as the conditions
complete, and, for the validation specifications of `specs/validation/`, the published
points of the reference drawn over the simulated curve. A terminal panel prints the
lines of `comnum run` as the conditions complete and those of `comnum verify` at the
end. The page is laid out as a small workbench: an explorer of the specifications of
`specs/tutorial/`, `specs/` and `specs/validation/`, the editor and the plot side by side (the sash between
them drags; when the grid gives several curves, one tab per curve next to **All**; a tab **Chain**
draws the blocks of the link on one line, the scopes under the arrow where they take the
signal), the terminal below (its sash too), a status bar; light and dark, the system
scheme by default and a switch in the title bar.

A specification that has a Python script in the documentation names it in its header,
`# Python: <url>`; the button **Python** next to **Run** then opens the page of the
script. Every specification of `specs/tutorial/` has one (the gallery "Along the
chain", whose scripts draw the same random numbers and find the same errors), and so
do the examples of `specs/` that a page of the gallery shows.

The engine is the one of the native build (the same runner, blocks and seeds), on the
one thread of a Web Worker: a point computed in the page is the point of `comnum run`,
to the last bit. Nothing leaves the browser.

## Build

The bindings are the crate `bindings/comnum-wasm` (wasm-bindgen). They need the target
`wasm32-unknown-unknown` and [wasm-pack](https://github.com/drager/wasm-pack):

```bash
rustup target add wasm32-unknown-unknown
cargo install wasm-pack      # or: brew install wasm-pack binaryen
just playground              # wasm-pack build … --out-dir playground/pkg
```

`just playground` runs

```bash
wasm-pack build bindings/comnum-wasm --target web --release --out-dir ../../playground/pkg --out-name comnum
```

which writes `playground/pkg/` (not tracked): `comnum.js`, the module loader, and
`comnum_bg.wasm`, about 2 MB (0.8 MB compressed), optimised by `wasm-opt` when it is
installed. The specifications of `specs/tutorial/`, `specs/` and `specs/validation/`
are embedded in the module by the build script of the crate (`capture_16qam`, which
reads a file, is left out): rebuild after changing one.

## Serve

The page is static, but a module worker needs HTTP (not `file://`):

```bash
just playground-serve        # python3 -m http.server 8765 --directory playground
```

then open <http://localhost:8765/>. `?spec=<name>` opens a specification of the explorer.
CodeMirror 6 (the editor) and Plotly (the plot) are loaded from a CDN; everything else
is in this folder: `index.html`, `style.css`, `app.js` (the page), `worker.js` (the
worker that loads the module and runs the campaign), `pkg/` (built).

## Signals along the chain

A `scope` block placed in the link (`{type: scope, view: constellation}`, or `spectrum`,
`eye`, `time`) takes the signal at that point of one traced trial and does nothing in a
campaign. When the specification has scopes, **Run** first traces trial 0 of its first
condition (`Spec::trace` in `comnum-spec`, the same random stream as the campaign) and
opens one tab per scope: the points in the complex plane, the power spectral density
(Welch, Hann window, from `comnum-dsp`) against the frequency over the symbol rate, the
eye of the real part over two symbols, or the real and imaginary parts against time.
When the grid has several conditions, a selector **traced** above a scope tab traces
trial 0 of another one. `specs/tutorial/01_awgn.yaml` is a one-trial example: 16-QAM over
AWGN, root-raised-cosine at eight samples per symbol, seen before and after the channel.
`specs/tutorial/02_ofdm.yaml` shows OFDM over the ETU channel (drawn from the `seed` of the
`tdl` block, the same in every condition) without an equaliser (`ofdm_rx` with
`estimation: none`), with zero forcing on the known channel, and on the channel
estimated by LMMSE from the pilots; `specs/tutorial/03_mimo.yaml`, 4 x 4 spatial
multiplexing over one Rayleigh matrix (the `seed` of `rayleigh`) with five detectors.

A scope tab has a **WAV** button: it downloads the first stream of the signal of that
scope as a WAV file (mono, 16-bit, 48 kHz) that plays it on a sound card, the complex
baseband taken as sampled at **baud** times its samples per symbol and put on the
audio **carrier** (`comnum::dsp::audio::upconvert`, a peak of 0.8 of the full scale
between two silences of a quarter of a second). The band `carrier ± baud × sps / 2`
must fit under 24 kHz. The file holds what the scope holds, its first `max_samples`
samples (4096 by default): `specs/tutorial/13_text_fsk.yaml`, a text in an HDLC frame on
four FSK tones, has a scope `message` long enough for the whole message, and its
header gives the lines of Python that read the text in a recording. The page only exports: a recording of the file played is
processed with the Python package, and the terminal prints the line that brings it back
to baseband (`comnum.audio_downconvert(comnum.read_wav("recording.wav")[0], carrier,
fs)`).

## Sharing a specification

**Share** puts the text of the specification in the fragment of the address,
`#yaml=<payload>` (deflate, then URL-safe base64; plain base64 where the browser has no
`CompressionStream`), and copies the link: about 700 characters for `tutorial_awgn` with
its comments. Opening the link loads the specification into the editor, under its
`name`; it runs only on **Run**. The fragment is never sent to the server, so a shared
specification needs no storage: a link in a mail or in the text of an exercise is the
whole of it.

## Deploy

The job `docs-python` of `.github/workflows/ci.yml` builds the module on a push to
`main` and copies the page and `pkg/` next to the documentation, under `/playground/` of
the GitHub Pages site (<https://com-rs.github.io/comnum/playground/>): no release step,
no command to run; the deployment follows the push. The page can be hosted by any
static server: the four files of this folder and `pkg/`, with `.wasm` served as
`application/wasm` (every common server does; GitHub Pages does).

## Files and API

The module exports (see `pkg/comnum.d.ts`):

- `specs()`: the specifications of the repository, as JSON (`path`, `name`,
  `description`, `validation`, `text`);
- `inspect(yaml)`: what a specification will run, before it runs: its conditions, its
  metrics, the expected values of its expectations on every condition (the published
  points and closed forms the page draws);
- `run(yaml, on_condition, on_batch)`: the campaign, every completed condition and
  the progress of the batches relayed to the callbacks as JSON, the results and the
  checks of the expectations returned at the end;
- `trace(yaml, condition)`: the signals at the `scope` blocks of trial 0 of a condition;
- `wav(re, im, fs, carrier_hz, audio_rate)`: the bytes of the WAV file of a traced signal.

A long run blocks the worker only; **Stop** terminates it and loads the module again.
In the console, `comnumPlayground.setText(yaml)` and `comnumPlayground.run()` script
the page.

## Speed

The browser runs the trials one after the other on one thread, with the native
kernels. On a laptop (Apple M-series), once the browser has optimised the module,
Chrome takes 1.8 to 2 times the native one-thread time: a sweep of 11 points of QPSK
over AWGN with 10⁶ bits per point 0.18 s against 0.105 s for
`comnum run --threads 1`, the example `qam_awgn` (33 conditions, 24 000 trials of 4096
symbols) 3.6 s against 2.0 s, `proakis_awgn` 2.5 s against 1.3 s.

**Cold start.** V8 (Chrome, Edge) runs a freshly loaded module in its baseline
compiler, about five times slower, and installs the optimised code in the background
over the next tens of seconds (20 s measured for this module), then caches it for the
next visit; a campaign started before that runs to its end in the baseline tier,
because a function already running is never swapped. The page probes the module every
1.5 s while idle and says in the status when the engine is optimised; a run started
earlier gets a note in the terminal. `?nocache=1` reloads the module past the caches,
to measure a cold start.

The validation specifications that take minutes natively on every core
(`hager2021_fig5`, `dvbs2_table13`) take as many minutes times the core count here:
use the short ones (`proakis_awgn`, `msk_bpsk`, `thompson2008_eq15`) or lower
`max_trials`.
