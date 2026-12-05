// RUN: marco -mc1 %s -emit-mlir-modelica -o - | FileCheck %s

// CHECK-LABEL: modelica.function @Foo
// CHECK:       modelica.assignment {
// CHECK-NEXT:      %[[x:.*]] = modelica.ref @x : tensor<3x!modelica.real>
// CHECK-NEXT:      %[[r:.*]] = modelica.ref @r : !modelica.object<@R>
// CHECK-NEXT:      %[[member:.*]] = modelica.member %[[r]], @x : (!modelica.object<@R>) -> tensor<3x!modelica.real>
// CHECK-NEXT:      modelica.assignment_sides %[[x]] = %[[member]]

record R
    Real[3] x;
end R;

function Foo
    input R r;
    output Real[3] x;
algorithm
    x := r.x;
end Foo;
