// RUN: marco-opt %s --split-input-file --insert-fmi3-info | FileCheck %s

// CHECK:       fmi3.model_name "Test"

bmodelica.model @Test {
}
