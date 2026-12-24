# Formal verification of DC-DC converters (experimental)

`pear_sim.formal` proves statements of the form *"the output voltage stays inside this band
from this time on, for every component value inside its tolerance and every start state in
this set"*. It does so by computing a set that contains every state the converter can reach,
not by simulating many cases. It is a Python library only (no CLI command and no MCP tool
yet) and its capability, `verification.formal.band_reachability`, is `experimental`.

The method is that of O. A. Beg, H. Abbas, T. T. Johnson and A. Davoudi, "Model Validation
and Formal Verification of PWM DC-DC Converters", IEEE Transactions on Circuits and Systems
I (read as the authors' preprint, which prints no volume or year): the converter as a hybrid
automaton, a conformance measure between model and measurement, and reachability analysis
against a voltage-band requirement. The paper runs
the reachability analysis in SpaceEx; this package has its own engine, written from the
mathematics, so that it runs inside PEARSim with no further dependency and so that every
rounding step can be accounted for. No code or text of the paper or of SpaceEx is included.

What is here, against the paper:

| Paper | Here |
|---|---|
| Buck as a hybrid automaton with three topologies (switch on, diode on, both off), open-loop PWM and hysteresis control (Section II, appendix) | `converters.pwm_automaton`, `converters.hysteretic_buck_automaton`; the appendix matrices are checked in exact rational arithmetic |
| Conformance degree of two hybrid trajectories (Definitions 3.2, 3.3) | `conformance.closeness`, `conformance.conformance_degree` |
| Parameter variation as interval matrices; reachable set; band requirement after a start-up time (Sections IV to VI) | `reach.reach`, `verify.verify_band`, `verify.verify_converter` |
| The two case studies (Section VI) | `cases.open_loop_buck`, `cases.hysteretic_buck` |
| — | boost and buck-boost (same three topologies), pulse-frequency control, a fixed-point argument for unbounded time, a falsification search, parameter-range splitting, component tolerances as constants (`constant=True`) |

## Use

```python
from pear_sim.formal.cases import hysteretic_buck

case = hysteretic_buck(tolerance=0.03)        # every parameter within +-3 %
verdict = case.verify(falsify_runs=4)
print(verdict.status, verdict.scope, verdict.bounds, verdict.margin)
# proved all_time (11.58, 13.44) 1.56          (band: 9 V to 15 V from 12 ms on)
```

For another converter, build the automaton and state the requirement:

```python
import numpy as np
from pear_sim.formal.converters import ConverterParameters, pwm_automaton
from pear_sim.formal.reach import ReachOptions
from pear_sim.formal.verify import BandRequirement, verify_converter
from pear_sim.formal.zonotope import Zonotope

parameters = ConverterParameters(
    vin=(11.988, 12.012), inductance=100e-6, capacitance=47e-6, load=(19.98, 20.02),
    r_inductor=0.05, r_switch=0.02,
)
verdict = verify_converter(
    lambda p: pwm_automaton("boost", p, duty=0.4, period=1 / 50e3),
    parameters,
    Zonotope.point(np.array([0.0, 12.0])),            # i_L = 0 A, v_C = 12 V
    BandRequirement(state_index=1, lower=18.0, upper=22.0, after=0.01),
    ReachOptions(step=1e-5, t_end=0.05, subsume_after=0.01),
    falsify_runs=4,
)
```

A parameter is a number or a `(low, high)` range. The states are `(i_L, v_C)`; for the
buck-boost `v_C` is the magnitude of the (negative) output voltage.

By default a parameter may move inside its range while the converter runs. A component
tolerance does not do that: the inductor has one value, unknown but fixed. `constant=True`
states this, and the analysis then proves far wider ranges (see "Constant parameters"):

```python
case = hysteretic_buck(tolerance=0.07, constant=True)   # +-7 %, each value fixed in time
verdict = case.verify(falsify_runs=4)
print(verdict.status, verdict.scope, verdict.parameter_semantics, verdict.bounds)
# proved all_time constant (11.56, 14.90)

automaton = pwm_automaton("boost", parameters, duty=0.4, period=1 / 50e3,
                          constant=("inductance", "capacitance"))   # the rest may vary
```

## What a verdict says

| `status` | Meaning | Rests on |
|---|---|---|
| `proved` | Every execution of the automaton satisfies the band. `scope` is `all_time` when a fixed point was found, `until_t_end` otherwise. | The enclosure argument below. |
| `falsified` | A simulated execution leaves the band. The `counterexample` holds the start state, the parameters and the generator seed; `verify.replay` runs it again. | A floating-point simulation of the automaton, not a proof. |
| `not_proved` | Neither. The analysis over-approximates, so this does **not** mean the requirement is violated. | — |

`parameter_semantics` says which parameter behaviour a proof covers:

- `time_varying`: each parameter may take any value in its range and may change with time.
  This is what a reachability run on an automaton built without `constant` proves. It
  includes every constant value, and it is more than a tolerance analysis needs, which
  costs precision (see Limits).
- `within_one_part`: after `split={"inductance": 2, ...}` each sub-range is analysed
  separately; the proof covers parameters that stay inside one sub-range, which again
  includes every constant value.
- `constant`: every parameter keeps one value for all time, anywhere in its range. This is
  what an automaton built with `constant=True` states, with or without `split` (a constant
  value lies in one of the sub-ranges). It is also the label of a `falsified` verdict whose
  counterexample has constant parameters. A `constant` proof says nothing about a
  parameter that drifts or is modulated: a supply with ripple, or a load that steps, needs
  `time_varying` for that parameter.
- `mixed`: the parameters named in `constant=(...)` keep one value; the others vary in
  time (inside one sub-range when the analysis was split). `automaton.symbols` and
  `automaton.time_varying` list which is which.

An `inconclusive` reachability run (resource limit reached, or the computed set grew past
`ReachOptions.max_magnitude`) always gives `not_proved`.

## The statement that is proved

`reach(automaton, initial, options)` returns segments `(mode, [t_lo, t_hi], set)`. The
claim: for every execution that starts in `initial`, whenever the execution is in mode `q`
at time `t <= t_end` with state `x`, some segment has mode `q`, contains `x` and has
`t_lo <= t <= t_hi`. With `status == "fixed_point"` the claim holds for all `t`, with the
time condition weakened for `t >= subsume_after` to "the segment contains `t` or ends after
`subsume_after`". `verify_band` reads the band off the segments and refuses a
`subsume_after` earlier than the requirement's start, because that weakening would
otherwise void the conclusion.

Executions are those of the automaton: a state flows in a mode while the mode's invariant
holds and the mode's clock has not run out; a guard edge *may* be taken whenever its guard
holds; the clock edge is taken when the clock runs out. "May" covers the urgent behaviour
of a real diode or comparator, and of `execution.simulate`, as a special case.

The argument, in the order the code applies it (details and inequalities are in the module
docstrings of `reach.py`, `zonotope.py` and `intervals.py`):

1. **One step of continuous flow.** With parameters in ranges the mode is
   `dx/dt = A0 x + b0 + w(t)`, `|w| <= A_rad |x| + b_rad`. A box that the step cannot leave
   is found first (Picard iteration). Variation of constants then bounds the set at the end
   of the step; the mean-value theorem bounds the set during the step.
2. **Matrix exponentials** are interval enclosures: a Taylor polynomial with a remainder
   bound, evaluated with outward rounding, then squared.
3. **Sets** are zonotopes (a centre plus a sum of line segments). A linear map of a zonotope
   is exact up to rounding, and the rounding is added to the set.
4. **Switching.** The part of a set that can take an edge is the set cut by the guard. In
   the plane the cut is computed from the polygon of the set, with the vertex rounding
   error added.
5. **Time** is exact rational arithmetic, so a PWM edge is taken at exactly `k T` and
   `d T`.
6. **Unbounded time.** When a set entering a mode is contained in a set that entered the
   same mode earlier (same clock phase), everything it can do has been explored already.
   Once every pending set is dropped this way, the segments cover all future time.
7. **Constant parameters.** With `constant=True` each matrix entry is an affine expression
   `mid + sum_k c_k delta_k + rem` in parameters `delta_k` in `[-1, 1]` that are the same in
   every mode and at every time (`affine.py`); a product of two parameters, such as
   `Vin / L`, gets a parameter of its own, which only enlarges what is covered. A set is
   then a family of slices, one for each `delta`: `c + G xi + H delta`. A flow step moves
   the part of the solution that is linear in `delta` into `H`, using the derivative of the
   matrix exponential with respect to each parameter, and bounds everything of higher order
   by a box that is added for every `delta` alike. The claim is correspondingly stronger:
   for every `delta`, the executions with these parameter values stay in the slices for that
   `delta` (`ReachResult.covers(..., delta=...)`), and the fixed point compares slice with
   slice.

## What the proof does not rest on, and what it does

- The enclosure does not rest on simulation. The simulations in the test-suite are evidence
  that the implementation matches the argument; they are not part of the argument.
- It rests on the arithmetic model (IEEE-754 binary64, round-to-nearest, with the stated
  bounds on accumulated rounding) and on the correctness of this code. The argument is
  written out and tested; it is **not machine-checked** by a proof assistant.
- It is a statement about the automaton. Whether the automaton describes a circuit is the
  question the conformance measure is for, and it needs measurements. Agreement with the
  PEARSim solver (below) is verification of one model against another, not validation
  against hardware.
- Absence of deadlock and of infinitely fast switching is not proved.

Evidence in the test-suite:

| Test file | Shows |
|---|---|
| `tests/test_formal_sets.py` | interval and matrix-exponential enclosures against exact rational arithmetic and closed forms; every zonotope operation against sampled points; mutation checks |
| `tests/test_formal_models.py` | converter matrices equal to those the PEARSim circuit compiler derives from a netlist (buck, boost, buck-boost) and to the paper's appendix; automaton executions equal to PEARSim solver waveforms in continuous and discontinuous conduction |
| `tests/test_formal_reach.py` | flow steps contain SciPy solutions with time-varying parameters; in nine scenarios every sampled state of simulated executions (constant and switching parameters) lies in a segment; the same check fails when a term of the enclosure is removed; tightness for exact data; fail-closed behaviour |
| `tests/test_formal_verify.py` | the six cases below are proved for all time and agree with long simulations; `not_proved` and `falsified` are told apart; counterexamples replay bit for bit |
| `tests/test_formal_constant.py` | constant parameters: the affine coefficient forms against the circuit matrices of sampled component values; step maps against SciPy exponentials for sampled parameter vectors; flow steps, the cut with a switching surface and the enclosure of several sets slice by slice; in six scenarios every sampled state lies in the slice of its own parameter vector; the check fails when the first-order term is dropped, when the dependence is mirrored and when it is carried through a switching surface unchanged; verdict labels |
| `tests/test_formal_conformance.py` | the closeness measure against closed forms and a brute-force evaluation of the definition; the automaton against the PEARSim solver, and against a circuit with a 20 % larger inductor |

## The paper's case studies

The paper gives `L = 2.65 mH`, `C = 2.2 mF`, `R = 10 ohm`, the supply, the switching
frequency and the requirement. It does not give the parasitic resistances, the duty cycle,
the hysteresis width, the tolerances or the initial state, so those are chosen here and
listed in `CaseStudy.assumed`. The results are therefore statements about this model. They
do not reproduce the paper's measurements or its SpaceEx timing table.

| Case | Stated in the paper | Chosen here | Result (parameters free to vary within the tolerance) |
|---|---|---|---|
| `open_loop_buck` | Vin 100 V, 60 kHz, 48 V +- 7 V from 25 ms | r_L 1.7 ohm, r_S 0.3 ohm, duty 0.576, start at (0 A, 0 V), tolerance +-1 % | proved, all time: v_C in [45.79, 51.24] V |
| `hysteretic_buck` | Vin 24 V, 12 V +- 3 V from 12 ms | r_L 0.8 ohm, thresholds 12 V +- 0.3 V, start at (0 A, 0 V), tolerance +-3 % | proved, all time: v_C in [11.58, 13.44] V |

Measured limits of these two cases: the open-loop buck is proved up to +-2 % (v_C in
[43.49, 53.55] V) and is inconclusive at +-3 %; the hysteretic buck is proved up to +-5 %
(v_C in [11.54, 14.99] V) and is inconclusive at +-10 %.

## Other converters

| Case | Converter and control | Tolerance | Requirement | Result |
|---|---|---|---|---|
| `pwm_boost` | boost 12 V to 20 V, open-loop PWM, 50 kHz | +-0.1 % | 20 V +- 2 V from 10 ms | proved, all time: [18.72, 20.90] V |
| `pwm_buck_boost` | buck-boost from 24 V, open-loop PWM, 20 kHz | +-0.2 % | 23.5 V +- 2.5 V from 20 ms | proved, all time: [22.00, 24.97] V |
| `pulse_frequency_boost` | boost, pulse-frequency control (pulse at 24 V, 2 A peak) | +-5 % | 24 V +- 0.5 V from 2 ms | proved, all time: [23.90, 24.14] V |
| `pulse_frequency_buck_boost` | buck-boost, pulse-frequency control (pulse at 15 V, 2 A peak) | +-5 % | 15 V +- 0.5 V from 2 ms | proved, all time: [14.95, 15.10] V |

The start-up of `pwm_boost` passes through discontinuous conduction, so the proof covers
all three topologies. Discontinuous steady states of the PWM boost and buck-boost are
analysed over a bounded time in `tests/test_formal_reach.py`.

## Constant parameters

The tables above let every parameter move inside its range while the converter runs. With
`constant=True` (each case constructor and each automaton builder takes it) every parameter
keeps one unknown value. The same engine then reaches further, measured on the same cases
and requirements, from the same start states:

| Case | Free to vary: proved up to | Constant: proved up to | Constant, next value tried |
|---|---|---|---|
| `open_loop_buck` | +-2 % | +-5 %: [43.87, 53.11] V | +-7 %: fixed point, but [41.74, 55.21] V leaves the band by 0.21 V (`not_proved`) |
| `hysteretic_buck` | +-5 % | +-7 %: [11.56, 14.90] V | +-10 %: fixed point, [11.52, 17.52] V (`not_proved`) |
| `pwm_boost` | +-0.1 % | +-0.4 %: [19.29, 20.34] V | +-0.5 %: inconclusive |
| `pwm_buck_boost` | +-0.2 % | +-0.5 %: [22.83, 24.14] V | +-0.7 %: inconclusive |
| `pulse_frequency_boost` | +-5 % | +-10 %: [23.85, 24.15] V | +-15 %: inconclusive |
| `pulse_frequency_buck_boost` | +-5 % | +-10 %: [14.93, 15.11] V | +-20 %: inconclusive |

At equal tolerance the enclosure is tighter as well: for `open_loop_buck` at +-1 % the
inductor current is enclosed in [4.33, 5.38] A instead of [2.89, 6.82] A, and the capacitor
voltage in [47.13, 49.89] V instead of [45.79, 51.24] V.

The defaults of the case constructors are unchanged (`constant=False`), so the results of
the earlier sections are reproduced as they are.

What `constant` assumes, and what it does not cover: a value that is fixed for the whole
execution. Temperature drift, ageing during the run, supply ripple and load steps are
variations in time; state those parameters as time-varying
(`constant=("inductance", "capacitance")` keeps only the named ones constant) or prove the
requirement with `constant=False`.

## Limits

These are measured on the cases above, and each of them makes the tool say `not_proved`,
never `proved` wrongly.

1. **Open-loop PWM with wide tolerances, parameters free to vary.** `pwm_boost` is
   inconclusive at +-0.3 %, from start-up and from a box around its steady state.
   `pwm_buck_boost` is inconclusive at +-0.5 % from start-up; from a box around its steady
   state +-0.5 % is proved and +-1 % is inconclusive. Two causes combine. A weakly damped
   open-loop converter amplifies a disturbance at its resonance, and time-varying
   parameters are such a disturbance. And each entry of the state matrix is bounded
   separately, so a tolerance that in fact scales a small net voltage is counted on each
   large term of it. The computed set then grows faster than the circuit damps it. The
   over-damped paper buck tolerates +-2 %; converters whose control law bounds the state
   (hysteresis, pulse-frequency) tolerate +-5 %. `split` narrows the ranges at the cost of
   one analysis per combination of parts.
2. **Constant parameters: what still limits the tolerance.** Three effects, in the order
   in which they matter on the cases above.
   - *Discontinuous conduction under a clock.* The instant at which the inductor current
     reaches zero depends on the parameters, but the analysis carries it as one time
     interval for all parameter values. Each value then stays in the idle topology for a
     time that is uncertain by the width of that interval, in every period, and this
     uncertainty is no longer tied to the parameters. The start-up of `pwm_boost` passes
     through discontinuous conduction for about ten periods; at +-1 % its enclosure agrees
     with simulated parameter samples until then and starts to grow there, and from
     +-0.5 % on the analysis is inconclusive. `pwm_buck_boost` is inconclusive from
     +-0.7 % with the same sign, many sets merged at `i_L = 0`; its run was not analysed
     further. From a box around its steady state (1.5 A to 1.8 A, 19.7 V to
     19.9 V), where the current never reaches zero, `pwm_boost` reaches a fixed point at
     +-2 % with v_C in [18.15, 21.57] V, inside its band, and at +-3 % with
     [17.67, 21.99] V, which leaves the band; at +-5 % it is inconclusive. Hysteresis and
     pulse-frequency control have no clock edge after the idle topology and are not
     affected.
   - *A set that straddles a boundary.* When some parameter values are in continuous and
     others in discontinuous conduction at the same instant, the set is cut by the
     invariant `i_L >= 0`, and a cut that removes part of a set gives up the dependence on
     the parameters for what remains. The result stays valid and is as wide as for
     parameters that vary.
   - *Second order.* Each step adds, for all parameter values alike, a box for the terms
     of second order in the tolerance. A weakly damped converter sums these boxes over
     many periods.
   Tracking the crossing time as a function of the parameters would remove the first
   effect; it is not implemented. The values in "Constant parameters" are therefore limits
   of this analysis, not of the converters.
3. **Time labels** of the segments get loose in automata without a clock when the
   switching phase is uncertain; state bounds are not affected.
4. **Two states.** The converter models have the states `(i_L, v_C)`. The set operations
   work in any dimension, but the analysis is tested on two-state automata only, and the
   polygon cut that keeps sets tight exists only in the plane. Compensator states (PI,
   type II/III) are therefore out of scope for now.
5. **Model.** Ideal switch and diode, series resistances, resistive load. No capacitor ESR,
   no saturation, no dead time, no input filter.
6. **Cost.** The cases above take seconds each; an analysis that does not converge is
   stopped by `max_symbolic_states`, `max_segments` or `max_magnitude`.

## Conformance

`conformance.closeness(a, b, tau=...)` returns the smallest `eps` for which two sampled
trajectories are `(T, J, tau, eps)`-close (Definition 3.2 of the paper): every sample of one
has a point of the other with the same jump count, within `tau` in time and `eps` in value.
`conformance_degree` is the largest such value over pairs recorded under the same input.
Between samples the trajectories are straight lines, and nothing is said about executions
that were not recorded: this is a comparison, not a proof. A waveform without jump counts
(a measurement, another simulator) is compared after `without_jumps()`.
