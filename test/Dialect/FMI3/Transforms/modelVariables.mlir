// RUN: marco-opt %s --split-input-file --export-fmi3-xml | FileCheck %s

// CHECK:       <?xml version="1.0" encoding="UTF-8"?>
// CHECK:       <ModelVariables>
// CHECK:       <Float64 name="time" valueReference="0" causality="independent"/>
// CHECK:       <Int32 name="a" valueReference="1" causality="parameter" variability="fixed" start="2"/>
// CHECK:       <Float64 name="x" valueReference="2"/>
// CHECK:       <Float64 name="u" valueReference="3" causality="parameter" variability="fixed" start="1 1">
// CHECK-NEXT:  <Dimension start="2"/>
// CHECK-NEXT:  </Float64>
// CHECK:       <Float64 name="der_x" valueReference="4" derivative="2"/>
// CHECK:       </ModelVariables>
// CHECK-NOT:   fmi3.start vr
// CHECK:       fmi3.starts [1 : i32, 3 : i32]


module {
    fmi3.model_name "Test"
    fmi3.instantiation_token "{TOKEN}"
    fmi3.model_desc {generationDateAndTime = "-"}
    fmi3.model_CoSimulation {modelIdentifier = "Test"}
    fmi3.start_time unspecified
    fmi3.end_time unspecified
    fmi3.variable "time"(vr = 0, causality = independent, variability = continuous, type = f64, {dimensions = []})
    fmi3.variable "a"(vr = 1, causality = parameter, variability = fixed, type = i32, {dimensions = [], is_exact_initial = true})
    fmi3.start vr = 1 {start_value = 2 : i32, type = i64}
    fmi3.variable "x"(vr = 2, causality = local, variability = continuous, type = f64, {dimensions = []})
    fmi3.variable "u"(vr = 3, causality = parameter, variability = fixed, type = f64, {dimensions = [2], is_exact_initial = true})
    fmi3.start vr = 3 {start_value = dense<1.000000e+00> : tensor<2xf64>, type = f64}
    fmi3.variable "der_x" (vr = 4, causality = local, variability = continuous, type = f64, {dimensions = []})
    fmi3.derivative vr = 4 {derived_vr = 2 : i32}
    fmi3.dynamic_dep vr = 4 {dynamic_deps = [2 : i32]}
}

