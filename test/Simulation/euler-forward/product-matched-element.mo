// RUN: marco %s --model=Test --solver=euler-forward -o %basename_t %link_flags -L %runtime_lib_dir -Wl,-rpath %runtime_lib_dir
// RUN: timeout 10 ./%basename_t --end-time=1 --time-step=0.5 --precision=3 | FileCheck %s
// RUN: marco %s -O2 --model=Test --solver=euler-forward -o %basename_t %link_flags -L %runtime_lib_dir -Wl,-rpath %runtime_lib_dir
// RUN: timeout 10 ./%basename_t --end-time=1 --time-step=0.5 --precision=3 | FileCheck %s

// COM: The products are the only equations computing x[2] and y[2, 1].

// CHECK: "time","x[1]","x[2]","x[3]","y[1,1]","y[1,2]","y[2,1]","y[2,2]"
// CHECK-NEXT: 0.000,2.000,3.000,1.000,2.000,3.000,5.000,1.000
// CHECK-NEXT: 0.500,2.000,3.000,1.500,2.000,3.000,5.000,1.500
// CHECK-NEXT: 1.000,2.000,3.000,2.000,2.000,3.000,5.000,2.000

model Test
  Real x[3];
  Real y[2, 2];
equation
  x[1] = 2;
  x[3] = time + 1;
  product(x) = 6 * (time + 1);
  y[1, 1] = 2;
  y[1, 2] = 3;
  y[2, 2] = time + 1;
  product(y) = 30 * (time + 1);
end Test;
