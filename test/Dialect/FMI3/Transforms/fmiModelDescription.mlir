// RUN: marco-opt %s --split-input-file --export-fmi3-xml | FileCheck %s

// CHECK:       <?xml version="1.0" encoding="UTF-8"?>
// CHECK:       <fmiModelDescription fmiVersion="3.0" modelName="Test" instantiationToken="{TOKEN}" generationTool="MARCO" generationDateAndTime="-" variableNamingConvention="structured">
// CHECK-NEXT:  <CoSimulation modelIdentifier="Test"
// CHECK-DAG:   maxOutputDerivativeOrder="0" 
// CHECK-DAG:   canHandleVariableCommunicationStepSize="false" 
// CHECK-DAG:   needsExecutionTool="false"
// CHECK-DAG:   canBeInstantiatedOnlyOncePerProcess="true"
// CHECK-DAG:   canGetAndSetFMUState="true"
// CHECK-SAME:  />
// CHECK-NEXT:  <DefaultExperiment startTime="0.000000e+00" stopTime="1.000000e+01"/>
// CHECK-NOT:   fmi3.model_name "Test"
// CHECK:       fmi3.instantiation_token
// CHECK-NOT:   fmi3.model_desc
// CHECK-NOT:   fmi3.model_CoSimulation
// CHECK-NOT:   fmi3.start_time
// CHECK-NOT:   fmi3.end_time

module {
    fmi3.model_name "Test"
    fmi3.instantiation_token "{TOKEN}"
    fmi3.model_desc {generationDateAndTime = "-"}
    fmi3.model_CoSimulation {modelIdentifier = "Test"}
    fmi3.start_time unspecified
    fmi3.end_time unspecified
}

// -----

// CHECK:       <?xml version="1.0" encoding="UTF-8"?>
// CHECK:       <fmiModelDescription fmiVersion="3.0" modelName="Test" instantiationToken="{TOKEN}" generationTool="MARCO" generationDateAndTime="-" variableNamingConvention="structured">
// CHECK-NEXT:  <CoSimulation modelIdentifier="Test" 
// CHECK-DAG:   maxOutputDerivativeOrder="0" 
// CHECK-DAG:   canHandleVariableCommunicationStepSize="false" 
// CHECK-DAG:   needsExecutionTool="false"
// CHECK-DAG:   canBeInstantiatedOnlyOncePerProcess="true"
// CHECK-DAG:   canGetAndSetFMUState="true"
// CHECK-SAME:  />
// CHECK-NEXT:  <DefaultExperiment startTime="1.000000e+00" stopTime="8.000000e+00"/>
// CHECK:       </fmiModelDescription>
// CHECK-NOT:   fmi3.model_name "Test"
// CHECK:       fmi3.instantiation_token
// CHECK-NOT:   fmi3.model_desc
// CHECK-NOT:   fmi3.model_CoSimulation
// CHECK-NOT:   fmi3.start_time
// CHECK-NOT:   fmi3.end_time

module {
    fmi3.model_name "Test"
    fmi3.instantiation_token "{TOKEN}"
    fmi3.model_desc {generationDateAndTime = "-"}
    fmi3.model_CoSimulation {modelIdentifier = "Test"}
    fmi3.start_time 1.0
    fmi3.end_time 8.0
}