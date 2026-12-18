Along the chain
===============

Thirteen links, each a Python script of about twenty lines that runs as is and draws
what the signal looks like after every step: a single-carrier link over noise, OFDM
over a multipath channel, MIMO detection, the Nyquist criterion, constellations,
carrier and timing synchronisation, equalisation, diversity, IQ imbalance, an ADC,
continuous-phase modulation and a text sent on four tones.

Every page opens with the chain as a diagram and the model as equations, then builds
the link with the functions of ``comnum`` on NumPy arrays: no hidden state, every
random number drawn from a generator the script holds.

**The same chain, declared.** Each script is the Python form of a specification of
``specs/tutorial/``, the YAML files that the `playground
<https://com-rs.github.io/comnum/playground/>`_ runs in the browser and ``comnum
run`` on the command line. A script draws its numbers from the random stream of the
first trial of its specification (:meth:`comnum.Rng.stream`), so that it finds the
same errors, one by one; its last section runs the specification with
:func:`comnum.run_spec` and checks it. The specification links back to its page.
