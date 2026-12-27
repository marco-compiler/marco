// RUN: bash %S/exportFMU.sh %S/Test_3.mo Test_3 %runtime_lib_dir
// RUN: python3 %S/run_all_test.py %S/stateModeTest.py  FMU/Test_3.fmu | FileCheck %s --check-prefix="STATE"
// STATE: PASS: Instantiated → InitializationMode → StepMode
// STATE: PASS: Instantiated → InitializationMode → StepMode→ Terminated 
// STATE: PASS: Invalid state transition rejected 
// STATE: PASS: Invalid state transition rejected
// STATE: PASS: Invalid state transition rejected 
// STATE: PASS: Invalid state operation rejected 
// STATE: PASS: Invalid state operation rejected 
// STATE: PASS: Exiting InitializationMode from Terminated was rejected
// STATE: PASS: Entering InitializationMode from Terminated was rejected
// STATE: PASS: Reset from Terminated followed by successful reinitialization
// STATE: PASS: Re-entering InitializationMode from initialization mode rejected
// STATE: PASS: Entering InitializationMode from step mode rejected
// STATE: PASS: Calling exitInitializationMode from StepMode was rejected
// STATE: PASS: Reset from Instantiated followed by initialization and simulation
// STATE: PASS: Reset from initialization mode followed by a reinitialization
// STATE: PASS: Reset from StepMode followed by reinitialization and simulation
// STATE-NOT: FAIL:
// STATE: Passed: 13/13
// STATE: Failed: 0/13

// RUN: python3 %S/run_all_test.py %S/variableAccessTest_3.py  FMU/Test_3.fmu | FileCheck %s --check-prefix="ACCESS"
// ACCESS-NOT: FAIL:
// ACCESS: Passed: 2/2
// ACCESS: Failed: 0/2

model Test_3
  constant Real gain = 2.0;
  Real x(start = 1.0, fixed = true);
equation
  der(x) = -gain * x;
end Test_3;