// RUN: marco -mc1 %s -emit-mlir-modelica -o - | FileCheck %s

// COM: The subscripts of the component apply to its own dimensions, which
// COM: follow the ones of the array of records.

// CHECK-LABEL: modelica.function @Foo
// CHECK:       modelica.assignment {
// CHECK-NEXT:      %[[x:.*]] = modelica.ref @x : tensor<3x!modelica.real>
// CHECK-NEXT:      %[[r:.*]] = modelica.ref @r : tensor<3x!modelica.object<@R>>
// CHECK-NEXT:      %[[member:.*]] = modelica.member %[[r]], @x : (tensor<3x!modelica.object<@R>>) -> tensor<3x2x!modelica.real>
// CHECK-NEXT:      %[[index:.*]] = modelica.constant #modelica<int 0>
// CHECK-NEXT:      %[[subscript:.*]] = modelica.subscript %[[member]][:, %[[index]]] : (tensor<3x2x!modelica.real>, !modelica.int) -> tensor<3x!modelica.real>
// CHECK-NEXT:      modelica.assignment_sides %[[x]] = %[[subscript]]

record R
    Real[2] x;
end R;

function Foo
    input R[3] r;
    output Real[3] x;
algorithm
    x := r.x[1];
end Foo;
