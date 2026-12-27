// RUN: marco %s --model=ElementWisePower --solver=euler-forward -o %basename_t %link_flags -L %runtime_lib_dir -Wl,-rpath %runtime_lib_dir && ./%basename_t --end-time=0.1 --time-step=0.1 --precision=3 | FileCheck %s

// CHECK: "time","a[1]","a[2]","b[1]","b[2]","w","x[1]","x[2]","y[1]","y[2]","z[1]","z[2]"
// CHECK-NEXT: 0.000,1.500,2.000,2.000,3.000,9.000,2.250,4.000,4.000,8.000,2.250,8.000

model ElementWisePower
    parameter Real a[2] = {1.5, 2.0};
    parameter Real b[2] = {2.0, 3.0};
    Real x[2];
    Real y[2];
    Real z[2];
    Real w;
equation
    x = a .^ 2;
    y = 2 .^ b;
    z = a .^ b;
    w = 3.0 .^ 2;
end ElementWisePower;
