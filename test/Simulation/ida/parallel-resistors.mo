// RUN: marco %s --model=Parallel.FromZero --solver=ida -o %basename_t-zero %link_flags -L %runtime_lib_dir -Wl,-rpath %runtime_lib_dir
// RUN: ./%basename_t-zero --end-time=1 --time-step=1 --precision=2 | FileCheck %s --check-prefix=ZERO
// RUN: marco %s --model=Parallel.FarFromZero --solver=ida -o %basename_t-far %link_flags -L %runtime_lib_dir -Wl,-rpath %runtime_lib_dir
// RUN: ./%basename_t-far --end-time=1 --time-step=1 --precision=2 --kinsol-max-newton-step=10 | FileCheck %s --check-prefix=FAR

// COM: Current source feeding an array of resistors in parallel, forming a
// COM: linear loop solved by KINSOL from an all-zero guess. The guess is either
// COM: already the solution, or farther from it than five steps of the default
// COM: maximum length, which is then increased.

// ZERO: "time","g.p.i","g.p.v"
// ZERO-NEXT: 0.00{{(,-?0[.]00)+$}}
// ZERO-NEXT: 1.00,{{-?}}0.00,{{-?}}0.00,-2.00,-2.00,-2.00,{{-?}}0.00,{{-?}}0.00,{{-?}}0.00,2.00,2.00,2.00,2.00,2.00,2.00,-6.00,2.00,6.00,{{-?}}0.00

// FAR: "time","g.p.i","g.p.v"
// FAR-NEXT: 0.00,{{-?}}0.00,{{-?}}0.00,-2.00,-2.00,-2.00,{{-?}}0.00,{{-?}}0.00,{{-?}}0.00,2.00,2.00,2.00,2.00,2.00,2.00,-6.00,2.00,6.00,{{-?}}0.00
// FAR-NEXT: 1.00,{{-?}}0.00,{{-?}}0.00,-4.00,-4.00,-4.00,{{-?}}0.00,{{-?}}0.00,{{-?}}0.00,4.00,4.00,4.00,4.00,4.00,4.00,-12.00,4.00,12.00,{{-?}}0.00

package Parallel
  connector Pin
    Real v;
    flow Real i;
  end Pin;

  model Ground
    Pin p;
  equation
    p.v = 0;
  end Ground;

  model Resistor
    Pin p, n;
  equation
    0 = p.i + n.i;
    p.v - n.v = p.i;
  end Resistor;

  model Source
    Pin p, n;
  equation
    0 = p.i + n.i;
  end Source;

  partial model Circuit
    Source s;
    Ground g;
    Resistor r[3];
  equation
    connect(s.p, g.p);

    for k in 1:3 loop
      connect(s.n, r[k].p);
      connect(r[k].n, g.p);
    end for;
  end Circuit;

  model FromZero
    extends Circuit;
  equation
    s.n.i = -6 * time;
  end FromZero;

  model FarFromZero
    extends Circuit;
  equation
    s.n.i = -6 * time - 6;
  end FarFromZero;
end Parallel;
