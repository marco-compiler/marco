// RUN: bash %S/exportFMU.sh %S/Test_1.mo Test_1 %runtime_lib_dir
// RUN: python3 %S/run_all_test.py %S/stateModeTest.py  FMU/Test_1.fmu | FileCheck %s --check-prefix="STATE"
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

// RUN: python3 %S/run_all_test.py %S/variableAccessTest_1.py  FMU/Test_1.fmu | FileCheck %s --check-prefix="ACCESS"
// ACCESS-NOT: FAIL:
// ACCESS: Passed: 9/9
// ACCESS: Failed: 0/9

// RUN: python3 %S/run_all_test.py %S/doStepEulerTest.py  FMU/Test_1.fmu | FileCheck %s --check-prefix="STEP"
// STEP-NOT: FAIL:
// STEP: Passed: 4/4
// STEP: Failed: 0/4

// RUN: python3 %S/run_all_test.py %S/FMUStateTest_1.py  FMU/Test_1.fmu | FileCheck %s --check-prefix="FMU_STATE"
// FMU_STATE-NOT: FAIL:
// FMU_STATE: Passed: 6/6
// FMU_STATE: Failed: 0/6

// RUN: bash %S/exportFMU.sh %S/Test_1.mo Test_1 %runtime_lib_dir --solver=ida
// RUN: python3 %S/run_all_test.py %S/doStepIDATest.py  FMU/Test_1.fmu | FileCheck %s --check-prefix="STEP_IDA"
// STEP_IDA-NOT: FAIL:
// STEP_IDA: Passed: 4/4
// STEP_IDA: Failed: 0/4

model Test_1
  parameter Real g[3] = {1, 2, 3};
  parameter Real b = 4;
  Real x[3];

initial equation
  x[1] = g[1] + g[2];
  x[2] = b + 1;
  x[3] = g[3] * x[2];

equation
  der(x) = g - x;

end Test_1;