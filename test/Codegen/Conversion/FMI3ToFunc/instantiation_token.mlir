// RUN: marco-opt %s --split-input-file --convert-fmi3-to-func | FileCheck %s

// CHECK:   llvm.mlir.global internal constant @instantiationToken("{TOKEN}\00")

// CHECK:       func.func @getInstantiationToken() -> !llvm.ptr {
// CHECK-DAG:       %[[addr:.*]] = llvm.mlir.addressof @instantiationToken : !llvm.ptr
// CHECK:           %[[ptr:.*]] = llvm.getelementptr %[[addr]][0, 0] : (!llvm.ptr) -> !llvm.ptr, !llvm.array<8 x i8>
// CHECK:           return %[[ptr]] : !llvm.ptr
// CHECK-NEXT:  }

fmi3.instantiation_token "{TOKEN}"
