// RUN: marco %s --model=RuntimeFunctionName --solver=euler-forward -o %basename_t %link_flags -L %runtime_lib_dir -Wl,-rpath %runtime_lib_dir && ./%basename_t --end-time=0 --precision=4 | FileCheck %s

// COM: The user function has the name of a runtime library function, which
// COM: must not replace it.

// CHECK: "time","x","y"
// CHECK-NEXT: 0.0000,1.0000,4.0000

function sin_f64_f64
    input Real u;
    output Real v;
algorithm
    v := 2 * u;
end sin_f64_f64;

model RuntimeFunctionName
    Real x;
    Real y;
equation
    x = sin(time + 3.14159265358979 / 2);
    y = sin_f64_f64(2);
end RuntimeFunctionName;
