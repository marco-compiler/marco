// RUN: marco-opt %s --split-input-file --canonicalize | FileCheck %s

// COM: Extracting an element from a broadcasted scalar gives the scalar itself.

// CHECK-LABEL: @constant
// CHECK-NOT: bmodelica.tensor
// CHECK: %[[value:.*]] = bmodelica.constant #bmodelica<real 2.960000e-01>
// CHECK-NOT: bmodelica.tensor
// CHECK: return %[[value]]

func.func @constant(%arg0: index, %arg1: index) -> !bmodelica.real {
    %0 = bmodelica.constant #bmodelica<real 0.296> : !bmodelica.real
    %1 = bmodelica.tensor.broadcast %0 : !bmodelica.real -> tensor<3x4x!bmodelica.real>
    %2 = bmodelica.tensor.extract %1[%arg0, %arg1] : tensor<3x4x!bmodelica.real>
    func.return %2 : !bmodelica.real
}

// -----

// COM: The value does not need to be known at compile time.

// CHECK-LABEL: @nonConstant
// CHECK-SAME: %[[value:.*]]: !bmodelica.real
// CHECK-NOT: bmodelica.tensor
// CHECK: return %[[value]]

func.func @nonConstant(%arg0: !bmodelica.real, %arg1: index) -> !bmodelica.real {
    %0 = bmodelica.tensor.broadcast %arg0 : !bmodelica.real -> tensor<3x!bmodelica.real>
    %1 = bmodelica.tensor.extract %0[%arg1] : tensor<3x!bmodelica.real>
    func.return %1 : !bmodelica.real
}

// -----

// CHECK-LABEL: @dynamicSize
// CHECK-SAME: %[[value:.*]]: !bmodelica.real
// CHECK-NOT: bmodelica.tensor
// CHECK: return %[[value]]

func.func @dynamicSize(%arg0: !bmodelica.real, %arg1: index, %arg2: index) -> !bmodelica.real {
    %0 = bmodelica.tensor.broadcast %arg0, %arg1 : !bmodelica.real -> tensor<?x!bmodelica.real>
    %1 = bmodelica.tensor.extract %0[%arg2] : tensor<?x!bmodelica.real>
    func.return %1 : !bmodelica.real
}

// -----

// CHECK-LABEL: @view
// CHECK-SAME: %[[value:.*]]: !bmodelica.real
// CHECK-NOT: bmodelica.tensor
// CHECK: return %[[value]]

func.func @view(%arg0: !bmodelica.real, %arg1: index, %arg2: index) -> !bmodelica.real {
    %0 = bmodelica.tensor.broadcast %arg0 : !bmodelica.real -> tensor<3x4x!bmodelica.real>
    %1 = bmodelica.tensor.view %0[%arg1] : tensor<3x4x!bmodelica.real>, index -> tensor<4x!bmodelica.real>
    %2 = bmodelica.tensor.extract %1[%arg2] : tensor<4x!bmodelica.real>
    func.return %2 : !bmodelica.real
}

// -----

// CHECK-LABEL: @slice
// CHECK-SAME: %[[value:.*]]: !bmodelica.real
// CHECK-NOT: bmodelica.tensor
// CHECK: return %[[value]]

func.func @slice(%arg0: !bmodelica.real, %arg1: index, %arg2: index) -> !bmodelica.real {
    %0 = bmodelica.tensor.broadcast %arg0 : !bmodelica.real -> tensor<10x4x!bmodelica.real>
    %1 = bmodelica.constant #bmodelica.int_range<2, 6, 2>
    %2 = bmodelica.tensor.view %0[%1] : tensor<10x4x!bmodelica.real>, !bmodelica<range !bmodelica.int> -> tensor<3x4x!bmodelica.real>
    %3 = bmodelica.tensor.extract %2[%arg1, %arg2] : tensor<3x4x!bmodelica.real>
    func.return %3 : !bmodelica.real
}

// -----

// COM: The bounds of the slices are not known at compile time.

// CHECK-LABEL: @nestedDynamicSlices
// CHECK-SAME: %[[value:.*]]: !bmodelica.real
// CHECK-NOT: bmodelica.tensor
// CHECK: return %[[value]]

func.func @nestedDynamicSlices(%arg0: !bmodelica.real, %arg1: !bmodelica<range index>, %arg2: !bmodelica<range index>, %arg3: index) -> !bmodelica.real {
    %0 = bmodelica.tensor.broadcast %arg0 : !bmodelica.real -> tensor<10x4x!bmodelica.real>
    %1 = bmodelica.tensor.view %0[%arg1] : tensor<10x4x!bmodelica.real>, !bmodelica<range index> -> tensor<?x4x!bmodelica.real>
    %2 = bmodelica.tensor.view %1[%arg2, %arg3] : tensor<?x4x!bmodelica.real>, !bmodelica<range index>, index -> tensor<?x!bmodelica.real>
    %3 = bmodelica.tensor.extract %2[%arg3] : tensor<?x!bmodelica.real>
    func.return %3 : !bmodelica.real
}

// -----

// COM: The scalar is converted to the type of the elements.

// CHECK-LABEL: @differentType
// CHECK-SAME: %[[value:.*]]: !bmodelica.int
// CHECK-NOT: bmodelica.tensor
// CHECK: %[[cast:.*]] = bmodelica.cast %[[value]] : !bmodelica.int -> !bmodelica.real
// CHECK: return %[[cast]]

func.func @differentType(%arg0: !bmodelica.int, %arg1: index) -> !bmodelica.real {
    %0 = bmodelica.tensor.broadcast %arg0 : !bmodelica.int -> tensor<3x!bmodelica.real>
    %1 = bmodelica.tensor.extract %0[%arg1] : tensor<3x!bmodelica.real>
    func.return %1 : !bmodelica.real
}

// -----

// COM: The broadcast itself must not be folded into a constant, as all of its
// COM: elements would have to be stored.

// CHECK-LABEL: @broadcastNotMaterialized
// CHECK: %[[value:.*]] = bmodelica.constant #bmodelica<real 2.960000e-01>
// CHECK: %[[tensor:.*]] = bmodelica.tensor.broadcast %[[value]]
// CHECK: return %[[tensor]]

func.func @broadcastNotMaterialized() -> tensor<1000x1000x1000x!bmodelica.real> {
    %0 = bmodelica.constant #bmodelica<real 0.296> : !bmodelica.real
    %1 = bmodelica.tensor.broadcast %0 : !bmodelica.real -> tensor<1000x1000x1000x!bmodelica.real>
    func.return %1 : tensor<1000x1000x1000x!bmodelica.real>
}
