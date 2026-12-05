// RUN: marco -mc1 %s -emit-mlir-modelica -o - | FileCheck %s

// CHECK-LABEL: modelica.function @unorderedArguments
// CHECK:       modelica.external "C" "foo" output {
// CHECK-NEXT:      %[[z:.*]] = modelica.ref @z : !modelica.int
// CHECK-NEXT:      %[[y:.*]] = modelica.ref @y : !modelica.int
// CHECK-NEXT:      %[[x:.*]] = modelica.ref @x : !modelica.int
// CHECK-NEXT:      modelica.yield %[[z]], %[[y]], %[[x]]
// CHECK-NEXT:  }

function unorderedArguments
    input Integer x;
    input Integer y;
    output Integer z;
external "C" z = foo(y, x);
end unorderedArguments;
