// RUN: marco-opt %s --split-input-file --ownership-based-buffer-deallocation | FileCheck %s

// COM: The variables allocated on the heap and whose sizes are known when
// COM: declaring them (scalars, static arrays, and dynamic arrays with the
// COM: sizes given at the declaration) are deallocated, unless returned. The
// COM: ones allocated on the stack, and the dynamic arrays whose sizes are not
// COM: given at the declaration (which manage their own memory), are not, and
// COM: their returned values are cloned.

// CHECK-LABEL: @scalar
// CHECK:           %[[variable:.*]] = bmodelica.raw_variable {name = "x", output} : memref<f64>
// CHECK-NEXT:      %[[value:.*]] = arith.constant
// CHECK-NEXT:      bmodelica.raw_variable.set %[[variable]], %[[value]]
// CHECK-NEXT:      %[[result:.*]] = bmodelica.raw_variable.get %[[variable]]
// CHECK-NEXT:      %[[variableBase:.*]], %{{.*}} = memref.extract_strided_metadata %[[variable]]
// CHECK-NEXT:      bufferization.dealloc (%[[variableBase]] : memref<f64>) if (%{{.*}}){{$}}
// CHECK-NEXT:      return %[[result]]
// CHECK-NEXT:  }

func.func @scalar() -> f64 {
    %0 = bmodelica.raw_variable {name = "x", output} : memref<f64>
    %1 = arith.constant 1.0 : f64
    bmodelica.raw_variable.set %0, %1 : memref<f64>, f64
    %2 = bmodelica.raw_variable.get %0 : memref<f64> -> f64
    return %2 : f64
}

// -----

// CHECK-LABEL: @scalarOnStack
// CHECK:           %[[variable:.*]] = bmodelica.raw_variable {heap = false, name = "x", output} : memref<f64>
// CHECK-NEXT:      %[[value:.*]] = arith.constant
// CHECK-NEXT:      bmodelica.raw_variable.set %[[variable]], %[[value]]
// CHECK-NEXT:      %[[result:.*]] = bmodelica.raw_variable.get %[[variable]]
// CHECK-NEXT:      return %[[result]]
// CHECK-NEXT:  }

func.func @scalarOnStack() -> f64 {
    %0 = bmodelica.raw_variable {name = "x", output, heap = false} : memref<f64>
    %1 = arith.constant 1.0 : f64
    bmodelica.raw_variable.set %0, %1 : memref<f64>, f64
    %2 = bmodelica.raw_variable.get %0 : memref<f64> -> f64
    return %2 : f64
}

// -----

// CHECK-LABEL: @staticArray
// CHECK:           %[[variable:.*]] = bmodelica.raw_variable {name = "x", output} : memref<3xf64>
// CHECK-NEXT:      %[[alloc:.*]] = memref.alloc() : memref<3xf64>
// CHECK-NEXT:      bmodelica.raw_variable.set %[[variable]], %[[alloc]]
// CHECK-NEXT:      %[[result:.*]] = bmodelica.raw_variable.get %[[variable]]
// CHECK-NEXT:      %[[variableBase:.*]], %{{.*}}, %{{.*}}, %{{.*}} = memref.extract_strided_metadata %[[variable]]
// CHECK-NEXT:      %[[allocBase:.*]], %{{.*}}, %{{.*}}, %{{.*}} = memref.extract_strided_metadata %[[alloc]]
// CHECK-NEXT:      bufferization.dealloc (%[[variableBase]], %[[allocBase]] : memref<f64>, memref<f64>) if (%{{.*}}, %{{.*}}) retain (%[[result]] : memref<3xf64>)
// CHECK-NEXT:      return %[[result]]
// CHECK-NEXT:  }

func.func @staticArray() -> memref<3xf64> {
    %0 = bmodelica.raw_variable {name = "x", output} : memref<3xf64>
    %1 = memref.alloc() : memref<3xf64>
    bmodelica.raw_variable.set %0, %1 : memref<3xf64>, memref<3xf64>
    %2 = bmodelica.raw_variable.get %0 : memref<3xf64> -> memref<3xf64>
    return %2 : memref<3xf64>
}

// -----

// CHECK-LABEL: @protectedStaticArray
// CHECK:           %[[variable:.*]] = bmodelica.raw_variable {name = "x"} : memref<3xf64>
// CHECK-NEXT:      %[[alloc:.*]] = memref.alloc() : memref<3xf64>
// CHECK-NEXT:      bmodelica.raw_variable.set %[[variable]], %[[alloc]]
// CHECK-NEXT:      %[[array:.*]] = bmodelica.raw_variable.get %[[variable]]
// CHECK-NEXT:      %[[index:.*]] = arith.constant 0 : index
// CHECK-NEXT:      %[[result:.*]] = memref.load %[[array]][%[[index]]]
// CHECK-NEXT:      %[[variableBase:.*]], %{{.*}}, %{{.*}}, %{{.*}} = memref.extract_strided_metadata %[[variable]]
// CHECK-NEXT:      %[[allocBase:.*]], %{{.*}}, %{{.*}}, %{{.*}} = memref.extract_strided_metadata %[[alloc]]
// CHECK-NEXT:      bufferization.dealloc (%[[variableBase]], %[[allocBase]] : memref<f64>, memref<f64>) if (%{{.*}}, %{{.*}}){{$}}
// CHECK-NEXT:      return %[[result]]
// CHECK-NEXT:  }

func.func @protectedStaticArray() -> f64 {
    %0 = bmodelica.raw_variable {name = "x"} : memref<3xf64>
    %1 = memref.alloc() : memref<3xf64>
    bmodelica.raw_variable.set %0, %1 : memref<3xf64>, memref<3xf64>
    %2 = bmodelica.raw_variable.get %0 : memref<3xf64> -> memref<3xf64>
    %3 = arith.constant 0 : index
    %4 = memref.load %2[%3] : memref<3xf64>
    return %4 : f64
}

// -----

// CHECK-LABEL: @staticArrayOnStack
// CHECK:           %[[variable:.*]] = bmodelica.raw_variable {heap = false, name = "x", output} : memref<3xf64>
// CHECK-NEXT:      %[[alloc:.*]] = memref.alloc() : memref<3xf64>
// CHECK-NEXT:      bmodelica.raw_variable.set %[[variable]], %[[alloc]]
// CHECK-NEXT:      %[[array:.*]] = bmodelica.raw_variable.get %[[variable]]
// CHECK-NEXT:      %[[result:.*]] = scf.if %{{.*}} -> (memref<3xf64>) {
// CHECK-NEXT:          scf.yield %[[array]]
// CHECK-NEXT:      } else {
// CHECK-NEXT:          %[[clone:.*]] = bufferization.clone %[[array]]
// CHECK-NEXT:          scf.yield %[[clone]]
// CHECK-NEXT:      }
// CHECK:           %[[allocBase:.*]], %{{.*}}, %{{.*}}, %{{.*}} = memref.extract_strided_metadata %[[alloc]]
// CHECK-NEXT:      %[[resultBase:.*]], %{{.*}}, %{{.*}}, %{{.*}} = memref.extract_strided_metadata %[[result]]
// CHECK-NEXT:      bufferization.dealloc (%[[allocBase]], %[[resultBase]] : memref<f64>, memref<f64>) if (%{{.*}}, %{{.*}}) retain (%[[result]] : memref<3xf64>)
// CHECK-NEXT:      return %[[result]]
// CHECK-NEXT:  }

func.func @staticArrayOnStack() -> memref<3xf64> {
    %0 = bmodelica.raw_variable {name = "x", output, heap = false} : memref<3xf64>
    %1 = memref.alloc() : memref<3xf64>
    bmodelica.raw_variable.set %0, %1 : memref<3xf64>, memref<3xf64>
    %2 = bmodelica.raw_variable.get %0 : memref<3xf64> -> memref<3xf64>
    return %2 : memref<3xf64>
}

// -----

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

// -----

// CHECK-LABEL: @protectedDynamicSizeGivenAtDeclaration
// CHECK-SAME:  (%[[size:.*]]: index) -> f64
// CHECK:           %[[variable:.*]] = bmodelica.raw_variable %[[size]] {name = "x"} : memref<?xf64>
// CHECK-NEXT:      %[[alloc:.*]] = memref.alloc(%[[size]]) : memref<?xf64>
// CHECK-NEXT:      bmodelica.raw_variable.set %[[variable]], %[[alloc]]
// CHECK-NEXT:      %[[array:.*]] = bmodelica.raw_variable.get %[[variable]]
// CHECK-NEXT:      %[[index:.*]] = arith.constant 0 : index
// CHECK-NEXT:      %[[result:.*]] = memref.load %[[array]][%[[index]]]
// CHECK-NEXT:      %[[variableBase:.*]], %{{.*}}, %{{.*}}, %{{.*}} = memref.extract_strided_metadata %[[variable]]
// CHECK-NEXT:      %[[allocBase:.*]], %{{.*}}, %{{.*}}, %{{.*}} = memref.extract_strided_metadata %[[alloc]]
// CHECK-NEXT:      bufferization.dealloc (%[[variableBase]], %[[allocBase]] : memref<f64>, memref<f64>) if (%{{.*}}, %{{.*}}){{$}}
// CHECK-NEXT:      return %[[result]]
// CHECK-NEXT:  }

func.func @protectedDynamicSizeGivenAtDeclaration(%arg0: index) -> f64 {
    %0 = bmodelica.raw_variable %arg0 {name = "x"} : memref<?xf64>
    %1 = memref.alloc(%arg0) : memref<?xf64>
    bmodelica.raw_variable.set %0, %1 : memref<?xf64>, memref<?xf64>
    %2 = bmodelica.raw_variable.get %0 : memref<?xf64> -> memref<?xf64>
    %3 = arith.constant 0 : index
    %4 = memref.load %2[%3] : memref<?xf64>
    return %4 : f64
}

// -----

// COM: The variable is deallocated once, and each of the assigned arrays is
// COM: deallocated.

// CHECK-LABEL: @dynamicSizeGivenAtDeclarationMultipleSets
// CHECK-SAME:  (%[[size:.*]]: index) -> memref<?xf64>
// CHECK:           %[[variable:.*]] = bmodelica.raw_variable %[[size]] {name = "x", output} : memref<?xf64>
// CHECK-NEXT:      %[[alloc0:.*]] = memref.alloc(%[[size]]) : memref<?xf64>
// CHECK-NEXT:      bmodelica.raw_variable.set %[[variable]], %[[alloc0]]
// CHECK-NEXT:      %[[alloc1:.*]] = memref.alloc(%[[size]]) : memref<?xf64>
// CHECK-NEXT:      bmodelica.raw_variable.set %[[variable]], %[[alloc1]]
// CHECK-NEXT:      %[[result:.*]] = bmodelica.raw_variable.get %[[variable]]
// CHECK-NEXT:      %[[variableBase:.*]], %{{.*}}, %{{.*}}, %{{.*}} = memref.extract_strided_metadata %[[variable]]
// CHECK-NEXT:      %[[alloc0Base:.*]], %{{.*}}, %{{.*}}, %{{.*}} = memref.extract_strided_metadata %[[alloc0]]
// CHECK-NEXT:      %[[alloc1Base:.*]], %{{.*}}, %{{.*}}, %{{.*}} = memref.extract_strided_metadata %[[alloc1]]
// CHECK-NEXT:      bufferization.dealloc (%[[variableBase]], %[[alloc0Base]], %[[alloc1Base]] : memref<f64>, memref<f64>, memref<f64>) if (%{{.*}}, %{{.*}}, %{{.*}}) retain (%[[result]] : memref<?xf64>)
// CHECK-NEXT:      return %[[result]]
// CHECK-NEXT:  }

func.func @dynamicSizeGivenAtDeclarationMultipleSets(%arg0: index) -> memref<?xf64> {
    %0 = bmodelica.raw_variable %arg0 {name = "x", output} : memref<?xf64>
    %1 = memref.alloc(%arg0) : memref<?xf64>
    bmodelica.raw_variable.set %0, %1 : memref<?xf64>, memref<?xf64>
    %2 = memref.alloc(%arg0) : memref<?xf64>
    bmodelica.raw_variable.set %0, %2 : memref<?xf64>, memref<?xf64>
    %3 = bmodelica.raw_variable.get %0 : memref<?xf64> -> memref<?xf64>
    return %3 : memref<?xf64>
}

// -----

// CHECK-LABEL: @dynamicSizeGivenAtDeclarationOnStack
// CHECK-SAME:  (%[[size:.*]]: index) -> memref<?xf64>
// CHECK:           %[[variable:.*]] = bmodelica.raw_variable %[[size]] {heap = false, name = "x", output} : memref<?xf64>
// CHECK-NEXT:      %[[alloc:.*]] = memref.alloc(%[[size]]) : memref<?xf64>
// CHECK-NEXT:      bmodelica.raw_variable.set %[[variable]], %[[alloc]]
// CHECK-NEXT:      %[[array:.*]] = bmodelica.raw_variable.get %[[variable]]
// CHECK-NEXT:      %[[result:.*]] = scf.if %{{.*}} -> (memref<?xf64>) {
// CHECK-NEXT:          scf.yield %[[array]]
// CHECK-NEXT:      } else {
// CHECK-NEXT:          %[[clone:.*]] = bufferization.clone %[[array]]
// CHECK-NEXT:          scf.yield %[[clone]]
// CHECK-NEXT:      }
// CHECK:           %[[allocBase:.*]], %{{.*}}, %{{.*}}, %{{.*}} = memref.extract_strided_metadata %[[alloc]]
// CHECK-NEXT:      %[[resultBase:.*]], %{{.*}}, %{{.*}}, %{{.*}} = memref.extract_strided_metadata %[[result]]
// CHECK-NEXT:      bufferization.dealloc (%[[allocBase]], %[[resultBase]] : memref<f64>, memref<f64>) if (%{{.*}}, %{{.*}}) retain (%[[result]] : memref<?xf64>)
// CHECK-NEXT:      return %[[result]]
// CHECK-NEXT:  }

func.func @dynamicSizeGivenAtDeclarationOnStack(%arg0: index) -> memref<?xf64> {
    %0 = bmodelica.raw_variable %arg0 {name = "x", output, heap = false} : memref<?xf64>
    %1 = memref.alloc(%arg0) : memref<?xf64>
    bmodelica.raw_variable.set %0, %1 : memref<?xf64>, memref<?xf64>
    %2 = bmodelica.raw_variable.get %0 : memref<?xf64> -> memref<?xf64>
    return %2 : memref<?xf64>
}

// -----

// CHECK-LABEL: @dynamicSizeNotGivenAtDeclaration
// CHECK-SAME:  (%[[size:.*]]: index) -> memref<?xf64>
// CHECK:           %[[variable:.*]] = bmodelica.raw_variable {name = "x", output} : memref<?xf64>
// CHECK-NEXT:      %[[alloc:.*]] = memref.alloc(%[[size]]) : memref<?xf64>
// CHECK-NEXT:      bmodelica.raw_variable.set %[[variable]], %[[alloc]]
// CHECK-NEXT:      %[[array:.*]] = bmodelica.raw_variable.get %[[variable]]
// CHECK-NEXT:      %[[result:.*]] = scf.if %{{.*}} -> (memref<?xf64>) {
// CHECK-NEXT:          scf.yield %[[array]]
// CHECK-NEXT:      } else {
// CHECK-NEXT:          %[[clone:.*]] = bufferization.clone %[[array]]
// CHECK-NEXT:          scf.yield %[[clone]]
// CHECK-NEXT:      }
// CHECK:           %[[allocBase:.*]], %{{.*}}, %{{.*}}, %{{.*}} = memref.extract_strided_metadata %[[alloc]]
// CHECK-NEXT:      %[[resultBase:.*]], %{{.*}}, %{{.*}}, %{{.*}} = memref.extract_strided_metadata %[[result]]
// CHECK-NEXT:      bufferization.dealloc (%[[allocBase]], %[[resultBase]] : memref<f64>, memref<f64>) if (%{{.*}}, %{{.*}}) retain (%[[result]] : memref<?xf64>)
// CHECK-NEXT:      return %[[result]]
// CHECK-NEXT:  }

func.func @dynamicSizeNotGivenAtDeclaration(%arg0: index) -> memref<?xf64> {
    %0 = bmodelica.raw_variable {name = "x", output} : memref<?xf64>
    %1 = memref.alloc(%arg0) : memref<?xf64>
    bmodelica.raw_variable.set %0, %1 : memref<?xf64>, memref<?xf64>
    %2 = bmodelica.raw_variable.get %0 : memref<?xf64> -> memref<?xf64>
    return %2 : memref<?xf64>
}

// -----

// CHECK-LABEL: @protectedDynamicSizeNotGivenAtDeclaration
// CHECK-SAME:  (%[[size:.*]]: index) -> f64
// CHECK:           %[[variable:.*]] = bmodelica.raw_variable {name = "x"} : memref<?xf64>
// CHECK-NEXT:      %[[alloc:.*]] = memref.alloc(%[[size]]) : memref<?xf64>
// CHECK-NEXT:      bmodelica.raw_variable.set %[[variable]], %[[alloc]]
// CHECK-NEXT:      %[[array:.*]] = bmodelica.raw_variable.get %[[variable]]
// CHECK-NEXT:      %[[index:.*]] = arith.constant 0 : index
// CHECK-NEXT:      %[[result:.*]] = memref.load %[[array]][%[[index]]]
// CHECK-NEXT:      %[[allocBase:.*]], %{{.*}}, %{{.*}}, %{{.*}} = memref.extract_strided_metadata %[[alloc]]
// CHECK-NEXT:      bufferization.dealloc (%[[allocBase]] : memref<f64>) if (%{{.*}}){{$}}
// CHECK-NEXT:      return %[[result]]
// CHECK-NEXT:  }

func.func @protectedDynamicSizeNotGivenAtDeclaration(%arg0: index) -> f64 {
    %0 = bmodelica.raw_variable {name = "x"} : memref<?xf64>
    %1 = memref.alloc(%arg0) : memref<?xf64>
    bmodelica.raw_variable.set %0, %1 : memref<?xf64>, memref<?xf64>
    %2 = bmodelica.raw_variable.get %0 : memref<?xf64> -> memref<?xf64>
    %3 = arith.constant 0 : index
    %4 = memref.load %2[%3] : memref<?xf64>
    return %4 : f64
}

// -----

// COM: Only some of the dynamic sizes are given at the declaration. The
// COM: variable manages its own memory, as the ones without sizes.

// CHECK-LABEL: @dynamicSizesPartiallyGivenAtDeclaration
// CHECK-SAME:  (%[[size:.*]]: index) -> memref<?x?xf64>
// CHECK:           %[[variable:.*]] = bmodelica.raw_variable %[[size]] {name = "x", output} : memref<?x?xf64>
// CHECK-NEXT:      %[[alloc:.*]] = memref.alloc(%[[size]], %[[size]]) : memref<?x?xf64>
// CHECK-NEXT:      bmodelica.raw_variable.set %[[variable]], %[[alloc]]
// CHECK-NEXT:      %[[array:.*]] = bmodelica.raw_variable.get %[[variable]]
// CHECK-NEXT:      %[[result:.*]] = scf.if %{{.*}} -> (memref<?x?xf64>) {
// CHECK-NEXT:          scf.yield %[[array]]
// CHECK-NEXT:      } else {
// CHECK-NEXT:          %[[clone:.*]] = bufferization.clone %[[array]]
// CHECK-NEXT:          scf.yield %[[clone]]
// CHECK-NEXT:      }
// CHECK:           %[[allocBase:.*]], %{{.*}}, %{{.*}}, %{{.*}} = memref.extract_strided_metadata %[[alloc]]
// CHECK-NEXT:      %[[resultBase:.*]], %{{.*}}, %{{.*}}, %{{.*}} = memref.extract_strided_metadata %[[result]]
// CHECK-NEXT:      bufferization.dealloc (%[[allocBase]], %[[resultBase]] : memref<f64>, memref<f64>) if (%{{.*}}, %{{.*}}) retain (%[[result]] : memref<?x?xf64>)
// CHECK-NEXT:      return %[[result]]
// CHECK-NEXT:  }

func.func @dynamicSizesPartiallyGivenAtDeclaration(%arg0: index) -> memref<?x?xf64> {
    %0 = bmodelica.raw_variable %arg0 {name = "x", output} : memref<?x?xf64>
    %1 = memref.alloc(%arg0, %arg0) : memref<?x?xf64>
    bmodelica.raw_variable.set %0, %1 : memref<?x?xf64>, memref<?x?xf64>
    %2 = bmodelica.raw_variable.get %0 : memref<?x?xf64> -> memref<?x?xf64>
    return %2 : memref<?x?xf64>
}
