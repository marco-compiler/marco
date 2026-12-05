// RUN: marco -mc1 %s -emit-mlir-modelica -o - | FileCheck %s

// CHECK-LABEL: modelica.function @explicitCall
// CHECK:       modelica.external "C" "foo" output {
// CHECK-NEXT:      %[[y:.*]] = modelica.ref @y : !modelica.int
// CHECK-NEXT:      %[[x:.*]] = modelica.ref @x : !modelica.int
// CHECK-NEXT:      modelica.yield %[[y]], %[[x]]
// CHECK-NEXT:  }

function explicitCall
    input Integer x;
    output Integer y;
external "C" y = foo(x);
end explicitCall;
