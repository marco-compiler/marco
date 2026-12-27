// RUN: marco %s --model=PartialDerivatives --solver=euler-forward -o %basename_t %link_flags -L %runtime_lib_dir -Wl,-rpath %runtime_lib_dir && ./%basename_t --end-time=0.1 --time-step=0.1 --precision=6 | FileCheck %s

// COM: The partial derivatives of the functions, at x = 0.3.

// CHECK: "time","acos","asin","atan","atan2","tan","tanh"
// CHECK-NEXT: 0.000000,-1.048285,1.048285,0.917431,-0.488998,1.095689,0.915137

function acosFunction
    input Real x;
    output Real y;
algorithm
    y := acos(x);
end acosFunction;

function acosDerivative = der(acosFunction, x);

function asinFunction
    input Real x;
    output Real y;
algorithm
    y := asin(x);
end asinFunction;

function asinDerivative = der(asinFunction, x);

function atanFunction
    input Real x;
    output Real y;
algorithm
    y := atan(x);
end atanFunction;

function atanDerivative = der(atanFunction, x);

function atan2Function
    input Real x;
    output Real y;
algorithm
    y := atan2(2.0, x);
end atan2Function;

function atan2Derivative = der(atan2Function, x);

function tanFunction
    input Real x;
    output Real y;
algorithm
    y := tan(x);
end tanFunction;

function tanDerivative = der(tanFunction, x);

function tanhFunction
    input Real x;
    output Real y;
algorithm
    y := tanh(x);
end tanhFunction;

function tanhDerivative = der(tanhFunction, x);

model PartialDerivatives
    Real acos;
    Real asin;
    Real atan;
    Real atan2;
    Real tan;
    Real tanh;
equation
    acos = acosDerivative(0.3);
    asin = asinDerivative(0.3);
    atan = atanDerivative(0.3);
    atan2 = atan2Derivative(0.3);
    tan = tanDerivative(0.3);
    tanh = tanhDerivative(0.3);
end PartialDerivatives;
