// RUN: marco %s --model=Derivative --solver=ida -o %basename_t %link_flags -L %runtime_lib_dir -Wl,-rpath %runtime_lib_dir
// RUN: ./%basename_t --end-time=1 --time-step=0.5 --precision=4 | FileCheck %s

// COM: The derivative given by the annotation is used to differentiate the
// COM: calls, as needed by the Jacobian of IDA: x = 1 / (1 + time).

// CHECK: "time","x"
// CHECK-NEXT: 0.0000,1.0000
// CHECK-NEXT: 0.5000,0.6667
// CHECK-NEXT: 1.0000,0.5000

function f
    input Real x;
    input Real k;
    output Real y;
algorithm
    y := k * x * x;
    annotation(derivative = df);
end f;

function df
    input Real x;
    input Real k;
    input Real dx;
    input Real dk;
    output Real dy;
algorithm
    dy := 2 * k * x * dx + x * x * dk;
end df;

function finv
    input Real y;
    input Real k;
    output Real x;
algorithm
    x := sqrt(y / k);
end finv;

model Derivative
    Real x(start = 1, fixed = true);
equation
    der(x) = -f(x, 1);
end Derivative;
