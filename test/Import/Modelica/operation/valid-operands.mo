// RUN: marco -mc1 %s -emit-mlir-modelica -o - | FileCheck %s

// COM: Logical operations can have more than two operands, and colons can be
// COM: used as subscripts.

// CHECK-LABEL: modelica.model @M
// CHECK:       %[[v:.*]] = modelica.ref @v
// CHECK-NEXT:  %{{.*}} = modelica.subscript %[[v]][:] : (tensor<3x!modelica.real>) -> tensor<3x!modelica.real>
// CHECK:       %[[and:.*]] = modelica.and
// CHECK:       %{{.*}} = modelica.and %[[and]], %{{.*}}
// CHECK:       %[[or:.*]] = modelica.or
// CHECK:       %{{.*}} = modelica.or %[[or]], %{{.*}}

model M
    Real[3] x;
    Real[3] v;
    Boolean a;
    Boolean b;
equation
    x = v[:];
    a = true and false and true;
    b = true or false or true;
end M;
