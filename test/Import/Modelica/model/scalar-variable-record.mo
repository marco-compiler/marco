// RUN: marco -mc1 %s -emit-mlir-modelica -o - | FileCheck %s

// CHECK:       modelica.package @Outer {
// CHECK-NEXT:      modelica.package @Test {
// CHECK-NEXT:          modelica.record @R {
// CHECK-NEXT:          }
// CHECK-NEXT:          modelica.model @M {
// CHECK-NEXT:              modelica.component @r : @R -> !modelica.object<@Outer::@Test::@R>

package Outer
    package Test
        record R
        end R;

        model M
            R r;
        end M;
    end Test;
end Outer;
