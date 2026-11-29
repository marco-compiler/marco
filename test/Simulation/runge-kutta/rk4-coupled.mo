// RUN: marco %s --model=Test --solver=rk4 -o %basename_t %link_flags -L %runtime_lib_dir -Wl,-rpath %runtime_lib_dir
// RUN: ./%basename_t --end-time=1 --time-step=0.25 --precision=6 | FileCheck %s

// The stages use the stage values of all the states.

// CHECK: "time","x","y"
// CHECK-NEXT: 0.000000,1.000000,0.000000
// CHECK-NEXT: 0.250000,0.968913,0.247396
// CHECK-NEXT: 0.500000,0.877587,0.479410
// CHECK-NEXT: 0.750000,0.731701,0.681618
// CHECK-NEXT: 1.000000,0.540325,0.841448
// CHECK-NOT: {{.}}

model Test
  Real x(start = 1, fixed = true);
  Real y(start = 0, fixed = true);
equation
  der(x) = -y;
  der(y) = x;
end Test;
