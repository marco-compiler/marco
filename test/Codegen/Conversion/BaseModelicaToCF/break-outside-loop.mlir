// RUN: not marco-opt %s --convert-bmodelica-to-cf 2>&1 | FileCheck %s

// CHECK: error: 'bmodelica.break' op must be within a for-loop or a while-loop

bmodelica.function @breakOutsideLoop {
    bmodelica.algorithm {
        bmodelica.break
    }
}
