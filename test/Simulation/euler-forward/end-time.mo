// RUN: marco %s --model=EndTime --solver=euler-forward -o %basename_t %link_flags -L %runtime_lib_dir -Wl,-rpath %runtime_lib_dir && ./%basename_t --end-time=1 --time-step=0.3 --precision=3 | FileCheck %s && ./%basename_t --end-time=0 --time-step=0.1 --precision=3 | FileCheck %s --check-prefix=ZERO && ./%basename_t --end-time=0.6 --time-step=0.00001 --precision=6 | tail -n 3 | FileCheck %s --check-prefix=MANY

// COM: The last step is shortened to end exactly at the end time.

// CHECK: "time","x"
// CHECK-NEXT: 0.000,0.000
// CHECK-NEXT: 0.300,0.300
// CHECK-NEXT: 0.600,0.600
// CHECK-NEXT: 0.900,0.900
// CHECK-NEXT: 1.000,1.000
// CHECK-EMPTY:

// COM: No step is performed when the end time is the start time.

// ZERO: "time","x"
// ZERO-NEXT: 0.000,0.000
// ZERO-EMPTY:

// COM: The rounding errors of the time don't accumulate over many steps, and
// COM: thus don't lead to a further, negligible step.

// MANY: 0.599980,0.599980
// MANY-NEXT: 0.599990,0.599990
// MANY-NEXT: 0.600000,0.600000
// MANY-EMPTY:

model EndTime
    Real x(start = 0, fixed = true);
equation
    der(x) = 1;
end EndTime;
