// RUN: marco -mc1 %s -emit-mlir-modelica -o - | FileCheck %s

// CHECK-LABEL: modelica.function @Foo
// CHECK:       modelica.assignment {
// CHECK-NEXT:      %[[r:.*]] = modelica.ref @r : !modelica.object<@R>
// CHECK-NEXT:      %[[member:.*]] = modelica.member %[[r]], @x : (!modelica.object<@R>) -> tensor<3x!modelica.real>
// CHECK-NEXT:      %[[x:.*]] = modelica.ref @x : tensor<3x!modelica.real>
// CHECK-NEXT:      modelica.assignment_sides %[[member]] = %[[x]]

record R
    Real[3] x;
end R;

function Foo
    input Real[3] x;
    output R r;
algorithm
    r.x := x;
end Foo;
