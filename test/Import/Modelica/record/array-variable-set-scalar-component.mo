// RUN: marco -mc1 %s -emit-mlir-modelica -o - | FileCheck %s

// CHECK-LABEL: modelica.function @Foo
// CHECK:       modelica.assignment {
// CHECK-NEXT:      %[[r:.*]] = modelica.ref @r : tensor<3x!modelica.object<@R>>
// CHECK-NEXT:      %[[member:.*]] = modelica.member %[[r]], @x : (tensor<3x!modelica.object<@R>>) -> tensor<3x!modelica.real>
// CHECK-NEXT:      %[[x:.*]] = modelica.ref @x : tensor<3x!modelica.real>
// CHECK-NEXT:      modelica.assignment_sides %[[member]] = %[[x]]

record R
    Real x;
end R;

function Foo
    input Real[3] x;
    output R[3] r;
algorithm
    r.x := x;
end Foo;
