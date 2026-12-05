// RUN: marco -mc1 %s -emit-mlir-modelica -o - | FileCheck %s

// CHECK-LABEL: modelica.function @Foo
// CHECK:       modelica.assignment {
// CHECK-NEXT:      %[[x:.*]] = modelica.ref @x : tensor<2x!modelica.real>
// CHECK-NEXT:      %[[r:.*]] = modelica.ref @r : tensor<3x!modelica.object<@R>>
// CHECK-NEXT:      %[[index:.*]] = modelica.constant #modelica<int 0>
// CHECK-NEXT:      %[[element:.*]] = modelica.subscript %[[r]][%[[index]]] : (tensor<3x!modelica.object<@R>>, !modelica.int) -> !modelica.object<@R>
// CHECK-NEXT:      %[[member:.*]] = modelica.member %[[element]], @x : (!modelica.object<@R>) -> tensor<2x!modelica.real>
// CHECK-NEXT:      modelica.assignment_sides %[[x]] = %[[member]]

record R
    Real[2] x;
end R;

function Foo
    input R[3] r;
    output Real[2] x;
algorithm
    x := r[1].x;
end Foo;
