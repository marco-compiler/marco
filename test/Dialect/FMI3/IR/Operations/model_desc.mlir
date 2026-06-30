// RUN: marco-opt %s --split-input-file --insert-fmi3-info | FileCheck %s

// CHECK:       fmi3.model_desc {generationDateAndTime = "{{[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z}}"
// CHECK-NOT:   fmiVersion = "{{[^0-9]+}}"
// CHECKSAME:   }

// CHECK:       fmi3.model_CoSimulation {modelIdentifier = "Test"}

bmodelica.model @Test {
}
