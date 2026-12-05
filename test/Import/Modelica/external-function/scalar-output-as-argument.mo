// RUN: marco -mc1 %s -emit-mlir-modelica -o - | FileCheck %s

// CHECK-LABEL: modelica.function @scalarOutputAsArgument
// CHECK:       modelica.external "C" "foo" {
// CHECK-NEXT:      %[[x:.*]] = modelica.ref @x : !modelica.int
// CHECK-NEXT:      modelica.yield %[[x]]
// CHECK-NEXT:  }

function scalarOutputAsArgument
    output Integer x;
external "C" foo(x);
end scalarOutputAsArgument;
