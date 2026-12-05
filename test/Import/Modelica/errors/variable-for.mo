// RUN: not marco -mc1 %s -emit-mlir-modelica -o - 2>&1 | FileCheck %s

// CHECK: error: unknown name 'j'
// CHECK-NOT: did you mean
// CHECK-NOT: {{[0-9]}}: error:

function Foo
    output Real[10] result;
algorithm
    for i in 1:10 loop
        result[j] := 0;
    end for;
end Foo;
