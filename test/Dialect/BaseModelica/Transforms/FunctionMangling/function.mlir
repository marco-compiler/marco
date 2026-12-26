// RUN: marco-opt %s --split-input-file --function-mangling | FileCheck %s

// CHECK: bmodelica.function @_M.foo
// CHECK-NOT: bmodelica.function @foo

bmodelica.function @foo {

}
