// RUN: split-file %s %t
// RUN: not marco -mc1 -emit-mlir-modelica -o - %t/integer.mo 2>&1 | FileCheck %s --check-prefix=INTEGER
// RUN: not marco -mc1 -emit-mlir-modelica -o - %t/dimension.mo 2>&1 | FileCheck %s --check-prefix=DIMENSION
// RUN: not marco -mc1 -emit-mlir-modelica -o - %t/real.mo 2>&1 | FileCheck %s --check-prefix=REAL
// RUN: not marco -mc1 -emit-mlir-modelica -o - %t/string.mo 2>&1 | FileCheck %s --check-prefix=STRING

// INTEGER: error: {{.*}}integer literal is too large
// DIMENSION: error: {{.*}}integer literal is too large
// REAL: error: {{.*}}real literal is too large
// STRING: error: {{.*}}the sides of the equation have incompatible types '!modelica.real' and '!modelica.string'

//--- integer.mo
model M
    Integer x;
equation
    x = 9223372036854775808;
end M;

//--- dimension.mo
model M
    Real[99999999999999999999] x;
end M;

//--- real.mo
model M
    Real x;
equation
    x = 1.0e400;
end M;

//--- string.mo
model M
    Real x;
equation
    x = "a";
end M;
