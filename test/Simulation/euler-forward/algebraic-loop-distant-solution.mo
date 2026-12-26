// RUN: marco %s --model=AlgebraicLoopDistantSolution --solver=euler-forward -o %basename_t %link_flags -L %runtime_lib_dir -Wl,-rpath %runtime_lib_dir && ./%basename_t --end-time=1 --time-step=1 --precision=6 | FileCheck %s

// COM: The solution is far from the initial guess (all zeros), so it can't be
// COM: reached with Newton steps of length 1.

// CHECK: "time","x[1]","x[2]","x[3]","x[4]","x[5]","x[6]","x[7]","x[8]","x[9]","x[10]"
// CHECK-NEXT: 0.000000,-1.617029,-2.234058,-3.085145,-4.021378,-4.978988,-5.915586,-6.767769,-7.387722,-7.395396,-5.798465
// CHECK-NEXT: 1.000000,-2.616938,-3.233875,-4.084688,-5.020190,-5.975882,-6.907455,-7.746483,-8.331993,-8.249498,-6.416499

model AlgebraicLoopDistantSolution
    Real x[10];
equation
    -2 * x[1] + x[2] = time + 1;
    for i in 2:9 loop
        x[i - 1] - 3 * x[i] + x[i + 1] = time + i;
    end for;
    x[9] - 3 * x[10] = time + 10;
end AlgebraicLoopDistantSolution;
