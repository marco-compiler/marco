// RUN: marco %s --model=Test --solver=rk4 -o %basename_t %link_flags -L %runtime_lib_dir -Wl,-rpath %runtime_lib_dir
// RUN: ./%basename_t --end-time=1 --time-step=0.25 --precision=6 | FileCheck %s

// The stages compute again the variables the derivatives depend on.

// CHECK: "time","x","y"
// CHECK-NEXT: 0.000000,0.000000,0.000000
// CHECK-NEXT: 0.250000,0.003906,0.062500
// CHECK-NEXT: 0.500000,0.062500,0.500000
// CHECK-NEXT: 0.750000,0.316406,1.687500
// CHECK-NEXT: 1.000000,1.000000,4.000000
// CHECK-NOT: {{.}}

model Test
  Real x(start = 0, fixed = true);
  Real y;
equation
  der(x) = y;
  y = 4 * time * time * time;
end Test;
