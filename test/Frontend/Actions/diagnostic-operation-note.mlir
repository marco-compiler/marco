// RUN: not marco -mc1 -emit-llvm -o /dev/null %s 2>&1 | FileCheck %s

// COM: The operations are printed within the diagnostics of the MLIR inputs.

// CHECK: error: 'bmodelica.tensor.extract' op out of bounds access
// CHECK: note: see current operation

func.func @outOfBounds(%arg0: tensor<3x!bmodelica.real>) -> !bmodelica.real {
    %0 = bmodelica.constant 5 : index
    %1 = bmodelica.tensor.extract %arg0[%0] : tensor<3x!bmodelica.real>
    func.return %1 : !bmodelica.real
}
