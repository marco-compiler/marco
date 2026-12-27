// RUN: marco %s --model=NonInvertibleFunctionLoop --solver=euler-forward -o %basename_t %link_flags -L %runtime_lib_dir -Wl,-rpath %runtime_lib_dir && ./%basename_t --end-time=0 --precision=3 | FileCheck %s

// COM: The algebraic loop contains a function without inverse, and thus it
// COM: can't be solved by substitution. It is solved with KINSOL.

// CHECK: "time","x","y"
// CHECK-NEXT: 0.000,-0.626,-0.899

function g
    input Real u;
    output Real v;
algorithm
    v := u ^ 3 + u;
end g;

model NonInvertibleFunctionLoop
    Real x;
    Real y;
equation
    x = g(y) + 1;
    y = x / 2 + sin(x);
end NonInvertibleFunctionLoop;
