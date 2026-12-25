// RUN: marco-opt %s --split-input-file --ownership-based-buffer-deallocation | FileCheck %s

// COM: Variable whose dynamic size is given at the declaration. It is
// COM: allocated once, and must thus be deallocated together with the array
// COM: assigned to it, while retaining the returned value.

// CHECK-LABEL: @dynamicSizeGivenAtDeclaration
// CHECK-SAME:  (%[[size:.*]]: index) -> memref<?xf64>
// CHECK:           %[[variable:.*]] = bmodelica.raw_variable %[[size]] {name = "x", output} : memref<?xf64>
// CHECK-NEXT:      %[[alloc:.*]] = memref.alloc(%[[size]]) : memref<?xf64>
// CHECK-NEXT:      bmodelica.raw_variable.set %[[variable]], %[[alloc]]
// CHECK-NEXT:      %[[result:.*]] = bmodelica.raw_variable.get %[[variable]]
// CHECK-NEXT:      %[[variableBase:.*]], %{{.*}}, %{{.*}}, %{{.*}} = memref.extract_strided_metadata %[[variable]]
// CHECK-NEXT:      %[[allocBase:.*]], %{{.*}}, %{{.*}}, %{{.*}} = memref.extract_strided_metadata %[[alloc]]
// CHECK-NEXT:      bufferization.dealloc (%[[variableBase]], %[[allocBase]] : memref<f64>, memref<f64>) if (%{{.*}}, %{{.*}}) retain (%[[result]] : memref<?xf64>)
// CHECK-NEXT:      return %[[result]]
// CHECK-NEXT:  }

func.func @dynamicSizeGivenAtDeclaration(%arg0: index) -> memref<?xf64> {
    %0 = bmodelica.raw_variable %arg0 {name = "x", output} : memref<?xf64>
    %1 = memref.alloc(%arg0) : memref<?xf64>
    bmodelica.raw_variable.set %0, %1 : memref<?xf64>, memref<?xf64>
    %2 = bmodelica.raw_variable.get %0 : memref<?xf64> -> memref<?xf64>
    return %2 : memref<?xf64>
}
