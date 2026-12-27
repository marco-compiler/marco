// RUN: marco %s --model=ParameterSubscripts --solver=euler-forward -o %basename_t %link_flags -L %runtime_lib_dir -Wl,-rpath %runtime_lib_dir && ./%basename_t --end-time=1 --time-step=1 --precision=3 | FileCheck %s

// COM: The subscripts depending on parameters are resolved also without the
// COM: optimizations.

// CHECK: "time","m","n","w","x[1]","x[2]","x[3]","y","z"
// CHECK-NEXT: 0.000,2.000,3.000,0.000,0.000,0.000,0.000,0.000,0.000
// CHECK-NEXT: 1.000,2.000,3.000,2.000,1.000,2.000,3.000,3.000,4.000

model ParameterSubscripts
    parameter Integer n = 3;
    parameter Integer m = n - 1;
    Real x[n];
    Real y;
    Real z;
    Real w;
equation
    x = {1, 2, 3} * time;
    y = x[n];
    z = x[n - 1] * 2;
    w = x[m];
end ParameterSubscripts;
