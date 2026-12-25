// RUN: marco %s --model=EndTime --solver=rk-bogacki-shampine -o %basename_t %link_flags -L %runtime_lib_dir -Wl,-rpath %runtime_lib_dir && ./%basename_t --end-time=1 --time-step=0.05 --precision=3 | FileCheck %s && ./%basename_t --end-time=0.6 --time-step=0.00001 --precision=6 | tail -n 3 | FileCheck %s --check-prefix=MANY

// COM: The simulation ends exactly at the end time, also when the adaptive
// COM: time step changes during the simulation.

// CHECK: "time","x","y"
// CHECK: {{^}}1.000,{{.*}}
// CHECK-EMPTY:

// COM: The rounding errors of the time don't accumulate over many steps, and
// COM: thus don't lead to a further, negligible step.

// MANY: {{^}}0.599980,{{.*}}
// MANY-NEXT: {{^}}0.599990,{{.*}}
// MANY-NEXT: {{^}}0.600000,{{.*}}
// MANY-EMPTY:

model EndTime
    Real x(start = 1, fixed = true);
    Real y(start = 0, fixed = true);
equation
    der(x) = -x + y;
    der(y) = -2 * y + sin(time);
end EndTime;
