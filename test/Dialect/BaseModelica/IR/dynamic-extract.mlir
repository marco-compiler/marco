// RUN: marco-opt %s | FileCheck %s

// COM: The constant indices of the dimensions whose sizes are not known at
// COM: compile time are not checked.

// CHECK-LABEL: @dynamic
// CHECK: bmodelica.tensor.extract

func.func @dynamic(%arg0: tensor<?x?x!bmodelica.real>) -> !bmodelica.real {
    %0 = bmodelica.constant 0 : index
    %1 = bmodelica.constant 1 : index
    %2 = bmodelica.tensor.extract %arg0[%0, %1] : tensor<?x?x!bmodelica.real>
    func.return %2 : !bmodelica.real
}
