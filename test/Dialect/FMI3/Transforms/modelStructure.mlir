// RUN: marco-opt %s --split-input-file --export-fmi3-xml | FileCheck %s

// CHECK:       <?xml version="1.0" encoding="UTF-8"?>
// CHECK:       <ModelStructure>
// CHECK:       <Output valueReference="3" dependencies="4" dependenciesKind="dependent"/>
// CHECK:       <ContinuousStateDerivative valueReference="6" dependencies="4" dependenciesKind="dependent"/>
// CHECK-DAG:   <InitialUnknown valueReference="3" dependencies="1 2" dependenciesKind="dependent dependent"/>
// CHECK-DAG:   <InitialUnknown valueReference="4" dependencies="2" dependenciesKind="dependent"/>
// CHECK-DAG:   <InitialUnknown valueReference="6" dependencies="3 2" dependenciesKind="dependent dependent"/>
// CHECK:       </ModelStructure>
// CHECK-NOT:   fmi3.derivative
// CHECK-NOT:   fmi3.outputs
// CHECK-NOT:   fmi3.unknowns
// CHECK-NOT:   fmi3.initial_dep
// CHECK-NOT:   fmi3.dynamic_dep


module {
    fmi3.model_name "Test"
    fmi3.instantiation_token "{TOKEN}"
    fmi3.model_desc {generationDateAndTime = "-"}
    fmi3.model_CoSimulation {modelIdentifier = "Test"}
    fmi3.start_time unspecified
    fmi3.end_time unspecified
    fmi3.derivative vr = 6 {derived_vr = 4 : i32}
    fmi3.outputs [3 : i32]
    fmi3.unknowns [3 : i32, 4 : i32, 6 : i32]
    fmi3.initial_dep vr = 3 {initial_deps = [1 : i32, 2 : i32]}
    fmi3.initial_dep vr = 4 {initial_deps = [2 : i32]}
    fmi3.initial_dep vr = 6 {initial_deps = [3 : i32, 2 : i32]}
    fmi3.dynamic_dep vr = 6 {dynamic_deps = [4 : i32]}
    fmi3.dynamic_dep vr = 3 {dynamic_deps = [4 : i32]}
}

