// RUN: marco -mc1 %s -emit-mlir-modelica -o - | FileCheck %s

// CHECK-LABEL: modelica.function @outputBooleanScalar
// CHECK-NEXT:  modelica.component output @y : @Boolean -> !modelica.bool

// CHECK-LABEL: modelica.function @outputIntegerScalar
// CHECK-NEXT:  modelica.component output @y : @Integer -> !modelica.int

// CHECK-LABEL: modelica.function @outputRealScalar
// CHECK-NEXT:  modelica.component output @y : @Real -> !modelica.real

// CHECK-LABEL: modelica.function @outputBooleanStaticArray
// CHECK-NEXT:  modelica.component output @y : @Boolean -> tensor<3x2x!modelica.bool> dims [3, 2]

// CHECK-LABEL: modelica.function @outputBooleanDynamicArray
// CHECK-NEXT:  modelica.component output @y : @Boolean -> tensor<?x?x!modelica.bool> dims [:, :]

// CHECK-LABEL: modelica.function @outputIntegerStaticArray
// CHECK-NEXT:  modelica.component output @y : @Integer -> tensor<3x2x!modelica.int> dims [3, 2]

// CHECK-LABEL: modelica.function @outputIntegerDynamicArray
// CHECK-NEXT:  modelica.component output @y : @Integer -> tensor<?x?x!modelica.int> dims [:, :]

// CHECK-LABEL: modelica.function @outputRealStaticArray
// CHECK-NEXT:  modelica.component output @y : @Real -> tensor<3x2x!modelica.real> dims [3, 2]

// CHECK-LABEL: modelica.function @outputRealDynamicArray
// CHECK-NEXT:  modelica.component output @y : @Real -> tensor<?x?x!modelica.real> dims [:, :]

// COM: The dimensions depending on other components are computed by a region.

// CHECK-LABEL: modelica.function @sizeDependingOnIntegerInput
// CHECK:       modelica.component output @y : @Real -> tensor<?x!modelica.real> dims [?] {
// CHECK-NEXT:      %[[n:.*]] = modelica.ref @n : !modelica.int
// CHECK-NEXT:      modelica.yield %[[n]]
// CHECK-NEXT:  }

// CHECK-LABEL: modelica.function @defaultValue
// CHECK:       modelica.component output @x : @Integer -> !modelica.int {
// CHECK-NEXT:      %[[value:.*]] = modelica.constant #modelica<int 10>
// CHECK-NEXT:      modelica.bind %[[value]]
// CHECK-NEXT:  }

function outputBooleanScalar
    output Boolean y;
algorithm
end outputBooleanScalar;



function outputIntegerScalar
    output Integer y;
algorithm
end outputIntegerScalar;



function outputRealScalar
    output Real y;
algorithm
end outputRealScalar;



function outputBooleanStaticArray
    output Boolean[3,2] y;
algorithm
end outputBooleanStaticArray;



function outputBooleanDynamicArray
    output Boolean[:,:] y;
algorithm
end outputBooleanDynamicArray;



function outputIntegerStaticArray
    output Integer[3,2] y;
algorithm
end outputIntegerStaticArray;



function outputIntegerDynamicArray
    output Integer[:,:] y;
algorithm
end outputIntegerDynamicArray;



function outputRealStaticArray
    output Real[3,2] y;
algorithm
end outputRealStaticArray;



function outputRealDynamicArray
    output Real[:,:] y;
algorithm
end outputRealDynamicArray;



function sizeDependingOnIntegerInput
    input Integer n;
    output Real[n] y;
algorithm
end sizeDependingOnIntegerInput;



function defaultValue
    output Integer x = 10;
algorithm
end defaultValue;
