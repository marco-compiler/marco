// RUN: marco-opt %s --split-input-file --convert-bmodelica-to-linalg | FileCheck %s

// CHECK-LABEL: @tensorTensor
// CHECK-SAME: (%[[arg0:.*]]: tensor<3xf64>, %[[arg1:.*]]: tensor<3xf64>) -> tensor<3xf64>
// CHECK: %[[destination:.*]] = tensor.empty() : tensor<3xf64>
// CHECK: %[[result:.*]] = linalg.generic {{.*}} ins(%[[arg0]], %[[arg1]] : tensor<3xf64>, tensor<3xf64>) outs(%[[destination]] : tensor<3xf64>) {
// CHECK-NEXT: ^{{.*}}(%[[base:.*]]: f64, %[[exponent:.*]]: f64, %{{.*}}: f64):
// CHECK-NEXT:     %[[pow:.*]] = bmodelica.pow %[[base]], %[[exponent]] : f64, f64 -> f64
// CHECK-NEXT:     linalg.yield %[[pow]]
// CHECK: return %[[result]]

func.func @tensorTensor(%arg0 : tensor<3xf64>, %arg1 : tensor<3xf64>) -> tensor<3xf64> {
    %0 = bmodelica.pow_ew %arg0, %arg1 : tensor<3xf64>, tensor<3xf64> -> tensor<3xf64>
    func.return %0 : tensor<3xf64>
}

// -----

// CHECK-LABEL: @scalarTensor
// CHECK-SAME: (%[[arg0:.*]]: f64, %[[arg1:.*]]: tensor<3xf64>) -> tensor<3xf64>
// CHECK: %[[destination:.*]] = tensor.empty() : tensor<3xf64>
// CHECK: %[[result:.*]] = linalg.generic {{.*}} ins(%[[arg1]] : tensor<3xf64>) outs(%[[destination]] : tensor<3xf64>) {
// CHECK-NEXT: ^{{.*}}(%[[exponent:.*]]: f64, %{{.*}}: f64):
// CHECK-NEXT:     %[[pow:.*]] = bmodelica.pow %[[arg0]], %[[exponent]] : f64, f64 -> f64
// CHECK-NEXT:     linalg.yield %[[pow]]
// CHECK: return %[[result]]

func.func @scalarTensor(%arg0 : f64, %arg1 : tensor<3xf64>) -> tensor<3xf64> {
    %0 = bmodelica.pow_ew %arg0, %arg1 : f64, tensor<3xf64> -> tensor<3xf64>
    func.return %0 : tensor<3xf64>
}

// -----

// CHECK-LABEL: @tensorScalar
// CHECK-SAME: (%[[arg0:.*]]: tensor<3x?xf64>, %[[arg1:.*]]: f64) -> tensor<3x?xf64>
// CHECK: %[[destination:.*]] = tensor.empty(%{{.*}}) : tensor<3x?xf64>
// CHECK: %[[result:.*]] = linalg.generic {{.*}} ins(%[[arg0]] : tensor<3x?xf64>) outs(%[[destination]] : tensor<3x?xf64>) {
// CHECK-NEXT: ^{{.*}}(%[[base:.*]]: f64, %{{.*}}: f64):
// CHECK-NEXT:     %[[pow:.*]] = bmodelica.pow %[[base]], %[[arg1]] : f64, f64 -> f64
// CHECK-NEXT:     linalg.yield %[[pow]]
// CHECK: return %[[result]]

func.func @tensorScalar(%arg0 : tensor<3x?xf64>, %arg1 : f64) -> tensor<3x?xf64> {
    %0 = bmodelica.pow_ew %arg0, %arg1 : tensor<3x?xf64>, f64 -> tensor<3x?xf64>
    func.return %0 : tensor<3x?xf64>
}
