// RUN: marco-opt %s --split-input-file --insert-fmi3-info | FileCheck %s

// CHECK:       fmi3.real_bitwidth 64
// CHECK:       fmi3.int_bitwidth 64


bmodelica.model @Test {

}

// -----

// CHECK:       fmi3.real_bitwidth 32
// CHECK:       fmi3.int_bitwidth 32

module attributes {dlti.dl_spec = #dlti.dl_spec<!bmodelica.int = ["size", 32], !bmodelica.real = ["size", 32]>}{

}