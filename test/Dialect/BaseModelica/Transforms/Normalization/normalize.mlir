// RUN: marco-opt %s --split-input-file --normalize | FileCheck %s

// COM: The nested views are merged into the access.

// CHECK-LABEL: @nestedViews
// CHECK-SAME: (%[[arg0:.*]]: tensor<5x4x!bmodelica.real>, %[[arg1:.*]]: index, %[[arg2:.*]]: index)
// CHECK-NOT: bmodelica.tensor.view
// CHECK: %[[result:.*]] = bmodelica.tensor.extract %[[arg0]][%[[arg1]], %[[arg2]]]
// CHECK: return %[[result]]

func.func @nestedViews(%arg0: tensor<5x4x!bmodelica.real>, %arg1: index, %arg2: index) -> !bmodelica.real {
    %0 = bmodelica.tensor.view %arg0[%arg1] : tensor<5x4x!bmodelica.real>, index -> tensor<4x!bmodelica.real>
    %1 = bmodelica.tensor.extract %0[%arg2] : tensor<4x!bmodelica.real>
    func.return %1 : !bmodelica.real
}

// -----

// COM: The computations are not folded.

// CHECK-LABEL: @constantOperands
// CHECK-DAG: %[[lhs:.*]] = bmodelica.constant #bmodelica<real 2.000000e+00>
// CHECK-DAG: %[[rhs:.*]] = bmodelica.constant #bmodelica<real 3.000000e+00>
// CHECK: %[[result:.*]] = bmodelica.add %[[lhs]], %[[rhs]]
// CHECK: return %[[result]]

func.func @constantOperands() -> !bmodelica.real {
    %0 = bmodelica.constant #bmodelica<real 2.0> : !bmodelica.real
    %1 = bmodelica.constant #bmodelica<real 3.0> : !bmodelica.real
    %2 = bmodelica.add %0, %1 : !bmodelica.real, !bmodelica.real -> !bmodelica.real
    func.return %2 : !bmodelica.real
}

// -----

// COM: The equal constants are not merged.

// CHECK-LABEL: @equalConstants
// CHECK-COUNT-2: bmodelica.constant #bmodelica<real 2.000000e+00>

func.func @equalConstants() -> (!bmodelica.real, !bmodelica.real) {
    %0 = bmodelica.constant #bmodelica<real 2.0> : !bmodelica.real
    %1 = bmodelica.constant #bmodelica<real 2.0> : !bmodelica.real
    func.return %0, %1 : !bmodelica.real, !bmodelica.real
}

// -----

// COM: The access to a broadcasted value is not simplified.

// CHECK-LABEL: @broadcast
// CHECK: %[[broadcast:.*]] = bmodelica.tensor.broadcast
// CHECK: bmodelica.tensor.extract %[[broadcast]]

func.func @broadcast(%arg0: !bmodelica.real, %arg1: index) -> !bmodelica.real {
    %0 = bmodelica.tensor.broadcast %arg0 : !bmodelica.real -> tensor<3x!bmodelica.real>
    %1 = bmodelica.tensor.extract %0[%arg1] : tensor<3x!bmodelica.real>
    func.return %1 : !bmodelica.real
}
