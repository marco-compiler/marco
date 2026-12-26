// RUN: marco %s --model=ReductionParameterRange --solver=euler-forward -O0 -o %basename_t %link_flags -L %runtime_lib_dir -Wl,-rpath %runtime_lib_dir && ./%basename_t --end-time=0 --precision=1 | FileCheck %s

// COM: The range of the reduction depends on a parameter, which must be
// COM: propagated also without optimizations.

// CHECK: "time","N","h[1,1]","h[1,2]","h[1,3]","h[2,1]","h[2,2]","h[2,3]","y[1]","y[2]"
// CHECK-NEXT: 0.0,3.0,1.0,2.0,3.0,2.0,4.0,6.0,6.0,12.0

model ReductionParameterRange
    parameter Integer N = 3;
    Real h[2, N];
    Real y[2];
equation
    for i in 1:2 loop
        for j in 1:N loop
            h[i, j] = i * j;
        end for;
        y[i] = sum(h[i, j] for j in 1:N);
    end for;
end ReductionParameterRange;
