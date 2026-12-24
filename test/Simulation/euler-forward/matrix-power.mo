// RUN: marco %s --model=MatrixPower --solver=euler-forward -o %basename_t %link_flags -L %runtime_lib_dir -Wl,-rpath %runtime_lib_dir && ./%basename_t --end-time=0.5 --time-step=0.25 --precision=3 | FileCheck %s

// COM: The exponent of w changes with time, and is zero at the start time.

// CHECK: "time","A[1,1]","A[1,2]","A[2,1]","A[2,2]","w[1,1]","w[1,2]","w[2,1]","w[2,2]","x[1,1]","x[1,2]","x[2,1]","x[2,2]","y[1,1]","y[1,2]","y[2,1]","y[2,2]","z[1,1]","z[1,2]","z[2,1]","z[2,2]"
// CHECK-NEXT: 0.000,1.000,2.000,3.000,4.000,1.000,0.000,0.000,1.000,1.000,0.000,0.000,1.000,1.000,2.000,3.000,4.000,37.000,54.000,81.000,118.000
// CHECK-NEXT: 0.250,1.000,2.000,3.000,4.000,7.000,10.000,15.000,22.000,1.000,0.000,0.000,1.000,1.000,2.000,3.000,4.000,37.000,54.000,81.000,118.000
// CHECK-NEXT: 0.500,1.000,2.000,3.000,4.000,1069.000,1558.000,2337.000,3406.000,1.000,0.000,0.000,1.000,1.000,2.000,3.000,4.000,37.000,54.000,81.000,118.000
// CHECK-EMPTY:

model MatrixPower
    parameter Real A[2,2] = {{1, 2}, {3, 4}};
    Real w[2,2];
    Real x[2,2];
    Real y[2,2];
    Real z[2,2];
equation
    w = A^integer(time * 10);
    x = A^0;
    y = A^1;
    z = A^3;
end MatrixPower;
