// RUN: marco %s --model=M --solver=euler-forward -o %basename_t %link_flags -L %runtime_lib_dir -Wl,-rpath %runtime_lib_dir
// RUN: ./%basename_t --precision=6 --end-time=1 --time-step=0.5 | FileCheck %s
// RUN: marco %s -O2 --model=M --solver=euler-forward -o %basename_t %link_flags -L %runtime_lib_dir -Wl,-rpath %runtime_lib_dir
// RUN: ./%basename_t --precision=6 --end-time=1 --time-step=0.5 | FileCheck %s

// COM: Arrays of records with array components can be built element by element
// COM: and passed to functions.

// CHECK: "time","s","y[1]","y[2]","y[3]"
// CHECK: 0.000000,6.000000,4.000000,5.000000,6.000000
// CHECK: 0.500000,9.000000,4.000000,5.500000,7.000000
// CHECK: 1.000000,12.000000,4.000000,6.000000,8.000000

record P
  Real x[3];
  Real w;
end P;

function second
  input P ps[2];
  output Real y[3];
algorithm
  y := ps[2].x;
end second;

function total
  input P ps[2];
  output Real s;
algorithm
  s := sum(ps[1].x) * ps[1].w + ps[2].w;
end total;

model M
  Real s;
  Real y[3];
equation
  s = total({P(x = (1 + time) * {1, 2, 3}, w = 1), P(x = {4, 5, 6}, w = 0)});
  y = second({P(x = {1, 2, 3}, w = 1), P(x = {4, 5 + time, 6 + 2 * time}, w = 0)});
end M;
