// RUN: marco -mc1 %s -emit-mlir-modelica -o - | FileCheck %s

// CHECK-LABEL: modelica.function @inputBooleanScalar
// CHECK-NEXT:  modelica.component input @x : @Boolean -> !modelica.bool

// CHECK-LABEL: modelica.function @inputIntegerScalar
// CHECK-NEXT:  modelica.component input @x : @Integer -> !modelica.int

// CHECK-LABEL: modelica.function @inputRealScalar
// CHECK-NEXT:  modelica.component input @x : @Real -> !modelica.real

// CHECK-LABEL: modelica.function @inputBooleanStaticArray
// CHECK-NEXT:  modelica.component input @x : @Boolean -> tensor<3x2x!modelica.bool> dims [3, 2]

// CHECK-LABEL: modelica.function @inputBooleanDynamicArray
// CHECK-NEXT:  modelica.component input @x : @Boolean -> tensor<?x?x!modelica.bool> dims [:, :]

// CHECK-LABEL: modelica.function @inputIntegerStaticArray
// CHECK-NEXT:  modelica.component input @x : @Integer -> tensor<3x2x!modelica.int> dims [3, 2]

// CHECK-LABEL: modelica.function @inputIntegerDynamicArray
// CHECK-NEXT:  modelica.component input @x : @Integer -> tensor<?x?x!modelica.int> dims [:, :]

// CHECK-LABEL: modelica.function @inputRealStaticArray
// CHECK-NEXT:  modelica.component input @x : @Real -> tensor<3x2x!modelica.real> dims [3, 2]

// CHECK-LABEL: modelica.function @inputRealDynamicArray
// CHECK-NEXT:  modelica.component input @x : @Real -> tensor<?x?x!modelica.real> dims [:, :]

function inputBooleanScalar
    input Boolean x;
algorithm
end inputBooleanScalar;



function inputIntegerScalar
    input Integer x;
algorithm
end inputIntegerScalar;



function inputRealScalar
    input Real x;
algorithm
end inputRealScalar;



function inputBooleanStaticArray
    input Boolean[3,2] x;
algorithm
end inputBooleanStaticArray;



function inputBooleanDynamicArray
    input Boolean[:,:] x;
algorithm
end inputBooleanDynamicArray;



function inputIntegerStaticArray
    input Integer[3,2] x;
algorithm
end inputIntegerStaticArray;



function inputIntegerDynamicArray
    input Integer[:,:] x;
algorithm
end inputIntegerDynamicArray;



function inputRealStaticArray
    input Real[3,2] x;
algorithm
end inputRealStaticArray;



function inputRealDynamicArray
    input Real[:,:] x;
algorithm
end inputRealDynamicArray;
