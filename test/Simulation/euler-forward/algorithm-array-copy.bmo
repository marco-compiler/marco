// RUN: marco %s --model=Test --solver=euler-forward -o %basename_t %link_flags -L %runtime_lib_dir -Wl,-rpath %runtime_lib_dir
// RUN: timeout 10 ./%basename_t --end-time=1 --time-step=1 --precision=1 | FileCheck %s
// RUN: marco %s -O2 --model=Test --solver=euler-forward -o %basename_t %link_flags -L %runtime_lib_dir -Wl,-rpath %runtime_lib_dir
// RUN: timeout 10 ./%basename_t --end-time=1 --time-step=1 --precision=1 | FileCheck %s

// COM: Copies of whole arrays need the general deallocation.

// CHECK: "time","b","n","v[1]","v[2]","v[3]","w[1]","w[2]","w[3]"
// CHECK-NEXT: 0.0,1.0,1{{(\.0)?}},1.0,0.0,0.0,1.0,0.0,0.0

model Test
  Real b;
  Integer n;
  Real[3] v;
  Real[3] w;
algorithm
  b := 0;
  n := 0;
  w := {0, 0, 0};
  v := {0, 0, 0};
  n := n + 1;
  w := v;
  w[n] := n;
  v := w;
  b := v[1] + v[2] + v[3];
end Test;
