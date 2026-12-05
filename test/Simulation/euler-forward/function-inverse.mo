// RUN: marco %s --model=Inverse --solver=euler-forward -o %basename_t %link_flags -L %runtime_lib_dir -Wl,-rpath %runtime_lib_dir
// RUN: ./%basename_t --end-time=1 --time-step=0.5 --precision=4 | FileCheck %s

// COM: The equation is solved for the argument of the function through the
// COM: inverse given by the annotation: z = sqrt((time + 1) / 2).

// CHECK: "time","z"
// CHECK-NEXT: 0.0000,0.7071
// CHECK-NEXT: 0.5000,0.8660
// CHECK-NEXT: 1.0000,1.0000

function f
    input Real x;
    input Real k;
    output Real y;
algorithm
    y := k * x * x;
    annotation(derivative = df, inverse(x = finv(y, k)));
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

model Inverse
    Real z;
equation
    f(z, 2) = time + 1;
end Inverse;
