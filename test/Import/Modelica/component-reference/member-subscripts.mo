// RUN: marco -mc1 -emit-mlir-modelica -o - %s | FileCheck %s

// COM: The subscripts of a part of a component reference apply to the
// COM: dimensions of the part, which follow the ones of the enclosing arrays of
// COM: objects that are not subscripted.

// CHECK-LABEL: modelica.model @M
// CHECK:       %[[a:.*]] = modelica.ref @a : tensor<3x!modelica.object<@M::@R>>
// CHECK-NEXT:  %[[x:.*]] = modelica.member %[[a]], @x : (tensor<3x!modelica.object<@M::@R>>) -> tensor<3x2x!modelica.real>
// CHECK:       %{{.*}} = modelica.subscript %[[x]][:, %{{.*}}] : (tensor<3x2x!modelica.real>, !modelica.int) -> tensor<3x!modelica.real>

model M
    record R
        Real x[2];
    end R;

    R a[3];
    Real y[3];
equation
    y = a.x[2];
end M;
