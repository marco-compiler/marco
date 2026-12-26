// RUN: marco %s --model=KinsolResidualTolerance --solver=euler-forward --bit-width=32 -o %basename_t %link_flags -L %runtime_lib_dir -Wl,-rpath %runtime_lib_dir && ./%basename_t --end-time=0 --precision=4 --kinsol-fnormtol=1e-3 | FileCheck %s

// COM: With 32-bit variables the residual can't get below about 1e-4, as the
// COM: terms of the equation are about 1000.

// CHECK: "time","w"
// CHECK-NEXT: 0.0000,9.9667

model KinsolResidualTolerance
    Real w;
equation
    w ^ 3 + w = 1000 * (1 + time);
end KinsolResidualTolerance;
