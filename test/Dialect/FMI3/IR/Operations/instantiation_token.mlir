// RUN: marco-opt %s --split-input-file --insert-fmi3-info | FileCheck %s

// CHECK:       fmi3.instantiation_token "{{[{][0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}[}]}}"

bmodelica.model @Test {
}
