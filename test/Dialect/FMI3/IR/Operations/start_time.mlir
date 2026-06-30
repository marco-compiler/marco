// RUN: marco-opt %s --split-input-file --insert-fmi3-info | FileCheck %s

// CHECK:       fmi3.start_time 1.0


bmodelica.model @Test attributes {experiment.start_time = 1.0 : f64} {

}