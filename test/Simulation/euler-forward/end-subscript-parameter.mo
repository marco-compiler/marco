// RUN: marco %s --model=EndSubscriptParameter --solver=euler-forward -o %basename_t %link_flags -L %runtime_lib_dir -Wl,-rpath %runtime_lib_dir && ./%basename_t --end-time=0 --precision=1 | FileCheck %s

// COM: The ranges of the slices depend on a parameter and on 'end'.

// CHECK: "time","M","x[1]","x[2]","x[3]","x[4]"
// CHECK-NEXT: 0.0,4.0,1.0,1.0,0.0,0.0

model EndSubscriptParameter
    parameter Integer M = 4;
    Real x[M];
equation
    x[1:div(M, 2)] = fill(1.0, div(M, 2));
    x[div(M, 2) + 1:end] = fill(0, M - div(M, 2));
end EndSubscriptParameter;
