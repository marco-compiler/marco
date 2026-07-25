// RUN: marco %s --model=Test -fmu -L %runtime_lib_dir -Wl,--whole-archive -lMARCORuntimeFMI3_static -lMARCORuntimePrinterDummy -Wl,--no-whole-archive -Wl,-rpath %runtime_lib_dir -no-link-runtime-main -shared -o %basename_t.so 
// RUN: python3 %S/simple_test_scalar.py %basename_t.so | FileCheck %s

// CHECK:         Calling FMI3()
// CHECK-NEXT:    True
// CHECK:         Calling getInstantiationToken()
// CHECK-NEXT:    b'{{[{][0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}[}]}}'
// CHECK:         Calling init()
// CHECK:         Calling getFloatVariableValue(1, value)
// CHECK-NEXT:    True
// CHECK-NEXT:    (1): [0.0]
// CHECK:         Calling setFloatVariableValue(1, new_value)
// CHECK-NEXT:    True
// CHECK:         Calling getFloatVariableValue(1, value)
// CHECK-NEXT:    True
// CHECK-NEXT:    (1): [2.0]
// CHECK:         Calling getFloatVariableValue(3, value)
// CHECK-NEXT:    False
// CHECK:         Calling setFloatVariableValue(3, new_value)
// CHECK-NEXT:    False
// CHECK:         Calling getFloatVariableValue(1, value)
// CHECK-NEXT:    True
// CHECK-NEXT:    (1): [2.0]

model Test
    Real x;
  initial equation
    x = 2;
  equation
    der(x) = 1 - x;
end Test;
