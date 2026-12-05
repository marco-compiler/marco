// RUN: marco %s --model=M --solver=euler-forward -o %basename_t %link_flags -L %runtime_lib_dir -Wl,-rpath %runtime_lib_dir
// RUN: ./%basename_t --precision=6 --end-time=1 --time-step=0.5 | FileCheck %s
// RUN: marco %s -O2 --model=M --solver=euler-forward -o %basename_t %link_flags -L %runtime_lib_dir -Wl,-rpath %runtime_lib_dir
// RUN: ./%basename_t --precision=6 --end-time=1 --time-step=0.5 | FileCheck %s

// COM: The declaration equations of the variables of functions are computed in
// COM: the order of their dependencies, not in the one of the declarations.

// CHECK: "time","y","z"
// CHECK: 0.000000,1.000000,0.000000
// CHECK: 0.500000,4.000000,1.000000
// CHECK: 1.000000,7.000000,2.000000

function f
  input Real x;
  input Real w = 2 * u;
  input Real u = x;
  output Real y;
protected
  Real a = b + 1;
  Real b = w + x;
algorithm
  y := a;
end f;

function g
  input Real x;
  output Real z;
algorithm
  z := 2 * x;
end g;

model M
  Real y;
  Real z;
equation
  y = f(time * 2);
  z = g(time);
end M;
