// RUN: marco-opt %s --split-input-file --convert-bmodelica-raw-variables | FileCheck %s

// CHECK-LABEL: @scalarVariableGet
// CHECK-NEXT:      %[[alloca:.*]] = memref.alloc() : memref<f64>
// CHECK-NEXT:      %[[result:.*]] = memref.load %[[alloca]][] : memref<f64>
// CHECK-NEXT:      return %[[result]] : f64
// CHECK-NEXT:  }

func.func @scalarVariableGet() -> f64 {
    %0 = bmodelica.raw_variable {name = "x"} : memref<f64>
    %1 = bmodelica.raw_variable.get %0 : memref<f64> -> f64
    return %1 : f64
}

// -----

// CHECK-LABEL: @scalarVariableSet
// CHECK-SAME:  (%[[arg0:.*]]: f64)
// CHECK-NEXT:      %[[alloca:.*]] = memref.alloc() : memref<f64>
// CHECK-NEXT:      memref.store %[[arg0]], %[[alloca]][] : memref<f64>
// CHECK-NEXT:      return
// CHECK-NEXT:  }

func.func @scalarVariableSet(%arg0: f64) {
    %0 = bmodelica.raw_variable {name = "x"} : memref<f64>
    bmodelica.raw_variable.set %0, %arg0 : memref<f64>, f64
    return
}

// -----

// CHECK-LABEL: @staticArrayVariableGet
// CHECK-NEXT:      %[[alloc:.*]] = memref.alloc() : memref<3x4xf64>
// CHECK-NEXT:      return %[[alloc]] : memref<3x4xf64>
// CHECK-NEXT:  }

func.func @staticArrayVariableGet() -> memref<3x4xf64> {
    %0 = bmodelica.raw_variable {name = "x"} : memref<3x4xf64>
    %1 = bmodelica.raw_variable.get %0 : memref<3x4xf64> -> memref<3x4xf64>
    return %1 : memref<3x4xf64>
}

// -----

// CHECK-LABEL: @staticArrayVariableSet
// CHECK-SAME:  (%[[arg0:.*]]: memref<3x4xf64>)
// CHECK-NEXT:      %[[alloc:.*]] = memref.alloc() : memref<3x4xf64>
// CHECK-NEXT:      memref.copy %[[arg0]], %[[alloc]] : memref<3x4xf64> to memref<3x4xf64>
// CHECK-NEXT:      return
// CHECK-NEXT:  }

func.func @staticArrayVariableSet(%arg0: memref<3x4xf64>) {
    %0 = bmodelica.raw_variable {name = "x"} : memref<3x4xf64>
    bmodelica.raw_variable.set %0, %arg0 : memref<3x4xf64>, memref<3x4xf64>
    return
}

// -----

// COM: The array is returned, and thus it is not deallocated.

// CHECK-LABEL: @dynamicArrayVariableGet
// CHECK-NEXT:      %[[alloca:.*]] = memref.alloca() : memref<memref<3x?xf64>>
// CHECK-NEXT:      %[[alloc:.*]] = memref.alloc() : memref<3x0xf64>
// CHECK-NEXT:      %[[cast:.*]] = memref.cast %[[alloc]] : memref<3x0xf64> to memref<3x?xf64>
// CHECK-NEXT:      memref.store %[[cast]], %[[alloca]][] : memref<memref<3x?xf64>>
// CHECK-NEXT:      %[[result:.*]] = memref.load %[[alloca]][] : memref<memref<3x?xf64>>
// CHECK-NEXT:      return %[[result]] : memref<3x?xf64>
// CHECK-NEXT:  }

func.func @dynamicArrayVariableGet() -> memref<3x?xf64> {
    %0 = bmodelica.raw_variable {name = "x"} : memref<3x?xf64>
    %1 = bmodelica.raw_variable.get %0 : memref<3x?xf64> -> memref<3x?xf64>
    return %1 : memref<3x?xf64>
}

// -----

// COM: The array is deallocated when exiting from the function.

// CHECK-LABEL: @dynamicArrayVariableSet
// CHECK-SAME:  (%[[arg0:.*]]: memref<3x?xf64>)
// CHECK-NEXT:      %[[alloca:.*]] = memref.alloca() : memref<memref<3x?xf64>>
// CHECK-NEXT:      %[[alloc_1:.*]] = memref.alloc() : memref<3x0xf64>
// CHECK-NEXT:      %[[cast:.*]] = memref.cast %[[alloc_1]] : memref<3x0xf64> to memref<3x?xf64>
// CHECK-NEXT:      memref.store %[[cast]], %[[alloca]][] : memref<memref<3x?xf64>>
// CHECK-NEXT:      %[[one:.*]] = arith.constant 1 : index
// CHECK-NEXT:      %[[dim:.*]] = memref.dim %[[arg0]], %[[one]]
// CHECK-NEXT:      %[[alloc_2:.*]] = memref.alloc(%[[dim]]) : memref<3x?xf64>
// CHECK-NEXT:      memref.copy %[[arg0]], %[[alloc_2]]
// CHECK-NEXT:      %[[load:.*]] = memref.load %[[alloca]][] : memref<memref<3x?xf64>>
// CHECK-NEXT:      memref.dealloc %[[load]] : memref<3x?xf64>
// CHECK-NEXT:      memref.store %[[alloc_2]], %[[alloca]][] : memref<memref<3x?xf64>>
// CHECK-NEXT:      %[[current:.*]] = memref.load %[[alloca]][] : memref<memref<3x?xf64>>
// CHECK-NEXT:      memref.dealloc %[[current]] : memref<3x?xf64>
// CHECK-NEXT:      return
// CHECK-NEXT:  }

func.func @dynamicArrayVariableSet(%arg0: memref<3x?xf64>) {
    %0 = bmodelica.raw_variable {name = "x"} : memref<3x?xf64>
    bmodelica.raw_variable.set %0, %arg0 : memref<3x?xf64>, memref<3x?xf64>
    return
}

// -----

// COM: The initial array is deallocated when exiting from the function.

// CHECK-LABEL: @dynamicArrayVariableUnused
// CHECK-NEXT:      %[[alloca:.*]] = memref.alloca() : memref<memref<3x?xf64>>
// CHECK-NEXT:      %[[alloc:.*]] = memref.alloc() : memref<3x0xf64>
// CHECK-NEXT:      %[[cast:.*]] = memref.cast %[[alloc]] : memref<3x0xf64> to memref<3x?xf64>
// CHECK-NEXT:      memref.store %[[cast]], %[[alloca]][] : memref<memref<3x?xf64>>
// CHECK-NEXT:      %[[current:.*]] = memref.load %[[alloca]][] : memref<memref<3x?xf64>>
// CHECK-NEXT:      memref.dealloc %[[current]] : memref<3x?xf64>
// CHECK-NEXT:      return
// CHECK-NEXT:  }

func.func @dynamicArrayVariableUnused() {
    %0 = bmodelica.raw_variable {name = "x"} : memref<3x?xf64>
    return
}

// -----

// COM: Each assignment deallocates the previous array, and the last one is
// COM: deallocated when exiting from the function.

// CHECK-LABEL: @dynamicArrayVariableMultipleSets
// CHECK-SAME:  (%[[arg0:.*]]: memref<3x?xf64>, %[[arg1:.*]]: memref<3x?xf64>)
// CHECK-NEXT:      %[[alloca:.*]] = memref.alloca() : memref<memref<3x?xf64>>
// CHECK-NEXT:      %[[alloc_1:.*]] = memref.alloc() : memref<3x0xf64>
// CHECK-NEXT:      %[[cast:.*]] = memref.cast %[[alloc_1]] : memref<3x0xf64> to memref<3x?xf64>
// CHECK-NEXT:      memref.store %[[cast]], %[[alloca]][] : memref<memref<3x?xf64>>
// CHECK-NEXT:      %[[one_1:.*]] = arith.constant 1 : index
// CHECK-NEXT:      %[[dim_1:.*]] = memref.dim %[[arg0]], %[[one_1]]
// CHECK-NEXT:      %[[alloc_2:.*]] = memref.alloc(%[[dim_1]]) : memref<3x?xf64>
// CHECK-NEXT:      memref.copy %[[arg0]], %[[alloc_2]]
// CHECK-NEXT:      %[[load_1:.*]] = memref.load %[[alloca]][] : memref<memref<3x?xf64>>
// CHECK-NEXT:      memref.dealloc %[[load_1]] : memref<3x?xf64>
// CHECK-NEXT:      memref.store %[[alloc_2]], %[[alloca]][] : memref<memref<3x?xf64>>
// CHECK-NEXT:      %[[one_2:.*]] = arith.constant 1 : index
// CHECK-NEXT:      %[[dim_2:.*]] = memref.dim %[[arg1]], %[[one_2]]
// CHECK-NEXT:      %[[alloc_3:.*]] = memref.alloc(%[[dim_2]]) : memref<3x?xf64>
// CHECK-NEXT:      memref.copy %[[arg1]], %[[alloc_3]]
// CHECK-NEXT:      %[[load_2:.*]] = memref.load %[[alloca]][] : memref<memref<3x?xf64>>
// CHECK-NEXT:      memref.dealloc %[[load_2]] : memref<3x?xf64>
// CHECK-NEXT:      memref.store %[[alloc_3]], %[[alloca]][] : memref<memref<3x?xf64>>
// CHECK-NEXT:      %[[current:.*]] = memref.load %[[alloca]][] : memref<memref<3x?xf64>>
// CHECK-NEXT:      memref.dealloc %[[current]] : memref<3x?xf64>
// CHECK-NEXT:      return
// CHECK-NEXT:  }

func.func @dynamicArrayVariableMultipleSets(%arg0: memref<3x?xf64>, %arg1: memref<3x?xf64>) {
    %0 = bmodelica.raw_variable {name = "x"} : memref<3x?xf64>
    bmodelica.raw_variable.set %0, %arg0 : memref<3x?xf64>, memref<3x?xf64>
    bmodelica.raw_variable.set %0, %arg1 : memref<3x?xf64>, memref<3x?xf64>
    return
}

// -----

// COM: The array is read but not returned, and thus it is deallocated.

// CHECK-LABEL: @dynamicArrayVariableGetNotReturned
// CHECK-NEXT:      %[[alloca:.*]] = memref.alloca() : memref<memref<3x?xf64>>
// CHECK-NEXT:      %[[alloc:.*]] = memref.alloc() : memref<3x0xf64>
// CHECK-NEXT:      %[[cast:.*]] = memref.cast %[[alloc]] : memref<3x0xf64> to memref<3x?xf64>
// CHECK-NEXT:      memref.store %[[cast]], %[[alloca]][] : memref<memref<3x?xf64>>
// CHECK-NEXT:      %[[array:.*]] = memref.load %[[alloca]][] : memref<memref<3x?xf64>>
// CHECK-NEXT:      %[[zero:.*]] = arith.constant 0 : index
// CHECK-NEXT:      %[[result:.*]] = memref.load %[[array]][%[[zero]], %[[zero]]]
// CHECK-NEXT:      %[[current:.*]] = memref.load %[[alloca]][] : memref<memref<3x?xf64>>
// CHECK-NEXT:      memref.dealloc %[[current]] : memref<3x?xf64>
// CHECK-NEXT:      return %[[result]] : f64
// CHECK-NEXT:  }

func.func @dynamicArrayVariableGetNotReturned() -> f64 {
    %0 = bmodelica.raw_variable {name = "x"} : memref<3x?xf64>
    %1 = bmodelica.raw_variable.get %0 : memref<3x?xf64> -> memref<3x?xf64>
    %2 = arith.constant 0 : index
    %3 = memref.load %1[%2, %2] : memref<3x?xf64>
    return %3 : f64
}

// -----

// COM: The array is returned through a cast, and thus it is not deallocated.

// CHECK-LABEL: @dynamicArrayVariableGetReturnedThroughCast
// CHECK-NEXT:      %[[alloca:.*]] = memref.alloca() : memref<memref<3x?xf64>>
// CHECK-NEXT:      %[[alloc:.*]] = memref.alloc() : memref<3x0xf64>
// CHECK-NEXT:      %[[cast:.*]] = memref.cast %[[alloc]] : memref<3x0xf64> to memref<3x?xf64>
// CHECK-NEXT:      memref.store %[[cast]], %[[alloca]][] : memref<memref<3x?xf64>>
// CHECK-NEXT:      %[[array:.*]] = memref.load %[[alloca]][] : memref<memref<3x?xf64>>
// CHECK-NEXT:      %[[result:.*]] = memref.cast %[[array]] : memref<3x?xf64> to memref<?x?xf64>
// CHECK-NEXT:      return %[[result]] : memref<?x?xf64>
// CHECK-NEXT:  }

func.func @dynamicArrayVariableGetReturnedThroughCast() -> memref<?x?xf64> {
    %0 = bmodelica.raw_variable {name = "x"} : memref<3x?xf64>
    %1 = bmodelica.raw_variable.get %0 : memref<3x?xf64> -> memref<3x?xf64>
    %2 = memref.cast %1 : memref<3x?xf64> to memref<?x?xf64>
    return %2 : memref<?x?xf64>
}

// -----

// COM: The array is deallocated only when exiting without returning it.

// CHECK-LABEL: @dynamicArrayVariableMultipleReturns
// CHECK-SAME:  (%[[arg0:.*]]: i1, %[[arg1:.*]]: memref<3x?xf64>)
// CHECK-NEXT:      %[[alloca:.*]] = memref.alloca() : memref<memref<3x?xf64>>
// CHECK-NEXT:      %[[alloc:.*]] = memref.alloc() : memref<3x0xf64>
// CHECK-NEXT:      %[[cast:.*]] = memref.cast %[[alloc]] : memref<3x0xf64> to memref<3x?xf64>
// CHECK-NEXT:      memref.store %[[cast]], %[[alloca]][] : memref<memref<3x?xf64>>
// CHECK-NEXT:      cf.cond_br %[[arg0]], ^[[bb1:.*]], ^[[bb2:.*]]
// CHECK-NEXT:  ^[[bb1]]:
// CHECK-NEXT:      %[[array:.*]] = memref.load %[[alloca]][] : memref<memref<3x?xf64>>
// CHECK-NEXT:      return %[[array]] : memref<3x?xf64>
// CHECK-NEXT:  ^[[bb2]]:
// CHECK-NEXT:      %[[current:.*]] = memref.load %[[alloca]][] : memref<memref<3x?xf64>>
// CHECK-NEXT:      memref.dealloc %[[current]] : memref<3x?xf64>
// CHECK-NEXT:      return %[[arg1]] : memref<3x?xf64>
// CHECK-NEXT:  }

func.func @dynamicArrayVariableMultipleReturns(%arg0: i1, %arg1: memref<3x?xf64>) -> memref<3x?xf64> {
    %0 = bmodelica.raw_variable {name = "x"} : memref<3x?xf64>
    cf.cond_br %arg0, ^bb1, ^bb2
^bb1:
    %1 = bmodelica.raw_variable.get %0 : memref<3x?xf64> -> memref<3x?xf64>
    return %1 : memref<3x?xf64>
^bb2:
    return %arg1 : memref<3x?xf64>
}

// -----

// COM: The assignment is within a nested region, whose terminator is not an
// COM: exit from the function. The array is deallocated only when exiting
// COM: from the function.

// CHECK-LABEL: @dynamicArrayVariableSetWithinNestedRegion
// CHECK-SAME:  (%[[arg0:.*]]: i1, %[[arg1:.*]]: memref<3x?xf64>)
// CHECK-NEXT:      %[[alloca:.*]] = memref.alloca() : memref<memref<3x?xf64>>
// CHECK-NEXT:      %[[alloc_1:.*]] = memref.alloc() : memref<3x0xf64>
// CHECK-NEXT:      %[[cast:.*]] = memref.cast %[[alloc_1]] : memref<3x0xf64> to memref<3x?xf64>
// CHECK-NEXT:      memref.store %[[cast]], %[[alloca]][] : memref<memref<3x?xf64>>
// CHECK-NEXT:      scf.if %[[arg0]] {
// CHECK-NEXT:          %[[one:.*]] = arith.constant 1 : index
// CHECK-NEXT:          %[[dim:.*]] = memref.dim %[[arg1]], %[[one]]
// CHECK-NEXT:          %[[alloc_2:.*]] = memref.alloc(%[[dim]]) : memref<3x?xf64>
// CHECK-NEXT:          memref.copy %[[arg1]], %[[alloc_2]]
// CHECK-NEXT:          %[[load:.*]] = memref.load %[[alloca]][] : memref<memref<3x?xf64>>
// CHECK-NEXT:          memref.dealloc %[[load]] : memref<3x?xf64>
// CHECK-NEXT:          memref.store %[[alloc_2]], %[[alloca]][] : memref<memref<3x?xf64>>
// CHECK-NEXT:      }
// CHECK-NEXT:      %[[current:.*]] = memref.load %[[alloca]][] : memref<memref<3x?xf64>>
// CHECK-NEXT:      memref.dealloc %[[current]] : memref<3x?xf64>
// CHECK-NEXT:      return
// CHECK-NEXT:  }

func.func @dynamicArrayVariableSetWithinNestedRegion(%arg0: i1, %arg1: memref<3x?xf64>) {
    %0 = bmodelica.raw_variable {name = "x"} : memref<3x?xf64>
    scf.if %arg0 {
        bmodelica.raw_variable.set %0, %arg1 : memref<3x?xf64>, memref<3x?xf64>
        scf.yield
    }
    return
}

// -----

// COM: Array variable whose dynamic sizes are known when declaring it.

// CHECK-LABEL: @sizedArrayVariableGet
// CHECK-SAME:  (%[[arg0:.*]]: index)
// CHECK-NEXT:      %[[alloc:.*]] = memref.alloc(%[[arg0]]) : memref<?x4xf64>
// CHECK-NEXT:      return %[[alloc]] : memref<?x4xf64>
// CHECK-NEXT:  }

func.func @sizedArrayVariableGet(%arg0: index) -> memref<?x4xf64> {
    %0 = bmodelica.raw_variable %arg0 {name = "x"} : memref<?x4xf64>
    %1 = bmodelica.raw_variable.get %0 : memref<?x4xf64> -> memref<?x4xf64>
    return %1 : memref<?x4xf64>
}
