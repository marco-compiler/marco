// RUN: marco-opt %s | marco-opt | FileCheck %s

// COM: The types of the ranges are printed in a form that can be parsed back.

// CHECK-LABEL: @ranges
// CHECK: bmodelica.range.bounded {{.*}} -> !bmodelica<range !bmodelica.int>
// CHECK: bmodelica.range.begin {{.*}} : !bmodelica<range !bmodelica.int> -> !bmodelica.int
// CHECK: bmodelica.range.size {{.*}} : !bmodelica<range !bmodelica.int>

func.func @ranges(%arg0: !bmodelica.int) -> (!bmodelica.int, index) {
    %0 = bmodelica.range.bounded %arg0, %arg0, %arg0 : !bmodelica.int, !bmodelica.int, !bmodelica.int -> !bmodelica<range !bmodelica.int>
    %1 = bmodelica.range.begin %0 : !bmodelica<range !bmodelica.int> -> !bmodelica.int
    %2 = bmodelica.range.size %0 : !bmodelica<range !bmodelica.int>
    func.return %1, %2 : !bmodelica.int, index
}
