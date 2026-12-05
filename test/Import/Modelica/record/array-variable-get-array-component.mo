// RUN: marco -mc1 %s -emit-mlir-modelica -o - | FileCheck %s

// CHECK-LABEL: modelica.function @Foo
// CHECK:       modelica.assignment {
// CHECK-NEXT:      %[[x:.*]] = modelica.ref @x : tensor<2x3x!modelica.real>
// CHECK-NEXT:      %[[r:.*]] = modelica.ref @r : tensor<2x!modelica.object<@R>>
// CHECK-NEXT:      %[[member:.*]] = modelica.member %[[r]], @x : (tensor<2x!modelica.object<@R>>) -> tensor<2x3x!modelica.real>
// CHECK-NEXT:      modelica.assignment_sides %[[x]] = %[[member]]

record R
    Real[3] x;
end R;

function Foo
    input R[2] r;
    output Real[2,3] x;
algorithm
    x := r.x;
end Foo;
