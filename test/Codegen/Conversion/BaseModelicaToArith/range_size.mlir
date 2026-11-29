// RUN: marco-opt %s --split-input-file --convert-bmodelica-to-arith | FileCheck %s

// CHECK-LABEL: @Integer
// CHECK: %[[range:.*]] = bmodelica.range.bounded %{{.*}}, %{{.*}}, %{{.*}}
// CHECK-DAG: %[[begin:.*]] = bmodelica.range.begin %[[range]]
// CHECK-DAG: %[[end:.*]] = bmodelica.range.end %[[range]]
// CHECK-DAG: %[[step:.*]] = bmodelica.range.step %[[range]]
// CHECK: %[[diff:.*]] = arith.subi %[[end]], %[[begin]]
// CHECK: %[[div:.*]] = arith.divsi %[[diff]], %[[step]]
// CHECK: %[[div_casted:.*]] = arith.index_cast %[[div]]
// CHECK: %[[one:.*]] = arith.constant 1
// CHECK: %[[add:.*]] = arith.addi %[[div_casted]], %[[one]]
// CHECK: %[[zero:.*]] = arith.constant 0 : index
// CHECK: %[[direction:.*]] = arith.muli %[[diff]], %[[step]]
// CHECK: %[[is_empty:.*]] = arith.cmpi slt, %[[direction]]
// CHECK: %[[size:.*]] = arith.select %[[is_empty]], %[[zero]], %[[add]]
// CHECK: return %[[size]]

func.func @Integer(%arg0: i64, %arg1: i64, %arg2: i64) -> index {
    %0 = bmodelica.range.bounded %arg0, %arg1, %arg2 : i64, i64, i64 -> !bmodelica<range i64>
    %1 = bmodelica.range.size %0 : !bmodelica<range i64>
    func.return %1 : index
}

// -----

// CHECK-LABEL: @Real
// CHECK: %[[diff:.*]] = arith.subf
// CHECK: %[[div:.*]] = arith.divf %[[diff]]
// CHECK: %[[div_int:.*]] = arith.fptosi %[[div]] : f64 to i64
// CHECK: arith.index_cast %[[div_int]] : i64 to index
// CHECK: arith.cmpf olt
// CHECK: %[[size:.*]] = arith.select
// CHECK: return %[[size]]

func.func @Real(%arg0: f64, %arg1: f64, %arg2: f64) -> index {
    %0 = bmodelica.range.bounded %arg0, %arg1, %arg2 : f64, f64, f64 -> !bmodelica<range f64>
    %1 = bmodelica.range.size %0 : !bmodelica<range f64>
    func.return %1 : index
}
