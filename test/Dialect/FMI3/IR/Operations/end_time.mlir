// RUN: marco-opt %s --split-input-file --insert-fmi3-info | FileCheck %s

// CHECK:       fmi3.end_time 5.0


bmodelica.model @Test attributes {experiment.end_time = 5.0 : f64} {

}