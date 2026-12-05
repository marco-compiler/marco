// RUN: marco %s --model=Test --solver=ida -o %basename_t %link_flags -L %runtime_lib_dir -Wl,-rpath %runtime_lib_dir
// RUN: timeout 10 ./%basename_t --end-time=1 --time-step=0.5 --precision=3 | FileCheck %s
// RUN: marco %s -O2 --model=Test --solver=ida -o %basename_t %link_flags -L %runtime_lib_dir -Wl,-rpath %runtime_lib_dir
// RUN: timeout 10 ./%basename_t --end-time=1 --time-step=0.5 --precision=3 | FileCheck %s

// COM: The time used by algorithms is the one of the solver.

// CHECK: "time","x","y"
// CHECK: 1.000,1.000,4.000

model Test
  Real x(start = 0, fixed = true);
  Real y;
equation
  der(x) = y;
algorithm
  y := 4 * time * time * time;
end Test;
