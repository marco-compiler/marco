// RUN: marco-opt %s --split-input-file --convert-bmodelica-to-runtime | FileCheck %s

// CHECK:     bmodelica.global_variable @time
// CHECK-DAG: bmodelica.global_variable @[[global_var:[^ ]+]]

// CHECK:       runtime.init_function {
// CHECK-DAG:       %[[zero:.*]] = bmodelica.constant #bmodelica<int 0>
// CHECK-DAG:       %[[x:.*]] = bmodelica.global_variable.get @[[global_var]]
// CHECK:           bmodelica.array.store %[[x]][], %[[zero]]
// CHECK-NEXT:      runtime.yield
// CHECK-NEXT:  }

module {
    bmodelica.model @Test {
        bmodelica.variable @x : !bmodelica.variable<!bmodelica.int>
    }
}

// -----

// CHECK:     bmodelica.global_variable @time
// CHECK-DAG: bmodelica.global_variable @[[global_var:[^ ]+]]

// CHECK:       runtime.init_function {
// CHECK-DAG:       %[[x:.*]] = bmodelica.global_variable.get @[[global_var]]
// CHECK-DAG:       %[[zero:.*]] = bmodelica.constant #bmodelica<int 0>
// CHECK-DAG:       %[[tensor:.*]] = bmodelica.tensor.broadcast %[[zero]] : !bmodelica.int -> tensor<3x!bmodelica.int>
// CHECK-DAG:       %[[array:.*]] = bmodelica.tensor.to_array %[[tensor]]
// CHECK:           bmodelica.array.copy %[[array]], %[[x]]
// CHECK-NEXT:      runtime.yield
// CHECK-NEXT:  }

module {
    bmodelica.model @Test {
        bmodelica.variable @x : !bmodelica.variable<3x!bmodelica.int>
    }
}
