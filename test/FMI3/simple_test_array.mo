// RUN: marco %s --model=Test -fmu -L %runtime_lib_dir -L %runtime_lib_dir -Wl,--whole-archive -lMARCORuntimeFMI3_static -lMARCORuntimePrinterDummy -Wl,--no-whole-archive -Wl,-rpath %runtime_lib_dir -no-link-runtime-main -shared -o %basename_t.so 
// RUN: python3 %S/simple_test_array.py %basename_t.so | FileCheck %s

// CHECK:         Calling FMI3()
// CHECK-NEXT:    True
// CHECK:         Calling getInstantiationToken()
// CHECK-NEXT:    b'{{{.*}}}'
// CHECK:         Calling init()
// CHECK:         Calling getIntegerVariableValue(1, n)
// CHECK-NEXT:    True
// CHECK-NEXT:    (1): 2
// CHECK:         Calling setIntegerVariableValue(1, new_n)
// CHECK-NEXT:    True
// CHECK:         Calling getIntegerVariableValue(1, n)
// CHECK-NEXT:    True
// CHECK-NEXT:    (1): 1
// CHECK:         Calling getFloatVariableValue(2, x0)
// CHECK-NEXT:    True
// CHECK-NEXT:    (2): [2.0, 4.0]
// CHECK:         Calling setFloatVariableValue(2, new_value)
// CHECK-NEXT:    True
// CHECK:         Calling getFloatVariableValue(2, x0)
// CHECK-NEXT:    True
// CHECK-NEXT:    (2): [5.0, 6.0]

model Test
  parameter Integer n = 2;
  parameter Real x0[n] = {2, 4};
  parameter Real u[n] = {1,1};
  Real x[n];
  parameter Boolean test[n] = {true, true};
initial equation
  x=x0;
equation
  der(x)=u-x;
end Test;
