// RUN: marco-opt %s --split-input-file --der-chain-rule | FileCheck %s

// COM: D[x[0] * x[1] * x[2]] = x'[0] * (x[1] * x[2]) + (x[0] * x'[1]) * x[2] + (x[0] * x[1]) * x'[2]

// CHECK-LABEL: @product_der
// CHECK:       bmodelica.algorithm {
// CHECK-DAG:       %[[i2:.*]] = bmodelica.constant 2 : index
// CHECK-DAG:       %[[i1:.*]] = bmodelica.constant 1 : index
// CHECK-DAG:       %[[i0:.*]] = bmodelica.constant 0 : index
// CHECK-DAG:       %[[x:.*]] = bmodelica.variable.get @x
// CHECK-DAG:       %[[der_x:.*]] = bmodelica.variable.get @der_x
// CHECK-DAG:       %[[x0:.*]] = bmodelica.tensor.extract %[[x]][%[[i0]]]
// CHECK-DAG:       %[[der_x0:.*]] = bmodelica.tensor.extract %[[der_x]][%[[i0]]]
// CHECK-DAG:       %[[x1:.*]] = bmodelica.tensor.extract %[[x]][%[[i1]]]
// CHECK-DAG:       %[[der_x1:.*]] = bmodelica.tensor.extract %[[der_x]][%[[i1]]]
// CHECK-DAG:       %[[x2:.*]] = bmodelica.tensor.extract %[[x]][%[[i2]]]
// CHECK-DAG:       %[[der_x2:.*]] = bmodelica.tensor.extract %[[der_x]][%[[i2]]]
// CHECK-DAG:       %[[prefix2:.*]] = bmodelica.mul %[[x0]], %[[x1]]
// CHECK-DAG:       %[[suffix0:.*]] = bmodelica.mul %[[x1]], %[[x2]]
// CHECK-DAG:       %[[term0:.*]] = bmodelica.mul %[[der_x0]], %[[suffix0]]
// CHECK-DAG:       %[[mul1:.*]] = bmodelica.mul %[[x0]], %[[der_x1]]
// CHECK-DAG:       %[[term1:.*]] = bmodelica.mul %[[mul1]], %[[x2]]
// CHECK-DAG:       %[[add1:.*]] = bmodelica.add %[[term0]], %[[term1]]
// CHECK-DAG:       %[[term2:.*]] = bmodelica.mul %[[prefix2]], %[[der_x2]]
// CHECK-DAG:       %[[add2:.*]] = bmodelica.add %[[add1]], %[[term2]]
// CHECK:           bmodelica.variable.set @y, %[[add2]]
// CHECK-NEXT:  }

bmodelica.function @product_der {
    bmodelica.variable @x : !bmodelica.variable<3x!bmodelica.real, input>
    bmodelica.variable @der_x : !bmodelica.variable<3x!bmodelica.real, input>
    bmodelica.variable @y : !bmodelica.variable<!bmodelica.real, output>

    bmodelica.algorithm {
        %0 = bmodelica.variable.get @x : tensor<3x!bmodelica.real>
        %1 = bmodelica.product %0 : tensor<3x!bmodelica.real> -> !bmodelica.real
        %2 = bmodelica.der %1 : !bmodelica.real -> !bmodelica.real
        bmodelica.variable.set @y, %2 : !bmodelica.real
    }
}
