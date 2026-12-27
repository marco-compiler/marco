// RUN: marco %s --model=ArrayScalarProduct --solver=euler-forward -o %basename_t %link_flags -L %runtime_lib_dir -Wl,-rpath %runtime_lib_dir && ./%basename_t --end-time=1 --time-step=1 --precision=3 | FileCheck %s

// CHECK: "time","x[1]","x[2]","y[1,1]","y[1,2]","y[2,1]","y[2,2]"
// CHECK-NEXT: 0.000,1.000,1.000,0.000,0.000,0.000,0.000
// CHECK-NEXT: 1.000,2.000,3.000,1.000,2.000,3.000,4.000

model ArrayScalarProduct
    Real x[2];
    Real y[2, 2];
equation
    x = {1, 2} * time + {1, 1};
    y = {{1, 2}, {3, 4}} * time;
end ArrayScalarProduct;
