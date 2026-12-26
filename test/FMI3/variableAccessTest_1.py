import sys

from fmpy import extract, read_model_description
from fmpy.fmi3 import FMU3Slave
from fmpy.fmi1 import FMICallException
import math
import numpy as np
from shutil import rmtree

def expect_error(action, msg):
    try:
        action()
    except FMICallException as error:
        assert error.status == 3, (
            f"Expected fmi3Error (3), received {error.status}"
        )
    else:
        raise AssertionError(msg)

CASES = [
    "valid_sequence",
    "get_set_before_after_init",
    "set_in_step_mode",
    "get_in_step_mode",
    "get_in_terminated",
    "set_in_terminated",
    "get_using_wrong_nValues",
    "set_using_wrong_nValues",
    "get_set_using_unvalid_vr"
]


def main():
    fmu_path, _, case_name = sys.argv[1:]

    md = read_model_description(fmu_path)
    directory = extract(fmu_path)

    fmu = None
    instantiated = False

    try:
        fmu = FMU3Slave(
            guid=md.guid,
            unzipDirectory=directory,
            modelIdentifier=md.coSimulation.modelIdentifier,
            instanceName="test",
        )
        
        vrs = {v.name: v.valueReference for v in md.modelVariables}      
        
        def logger(instanceEnvironment, status, category, message):
            if status != 0:  # Ignore fmi3OK messages
                text = message.decode("utf-8") if message else ""
                print(f"[FMI status={status}] {text}")

        fmu.instantiate(loggingOn=False, logMessage=logger)
        instantiated = True

        match case_name:
            case "valid_sequence":
                b = fmu.getFloat64([vrs['b']], nValues=1)[0]
                assert math.isclose(b, 4.0, rel_tol=1e-9, abs_tol=1e-10), f"Expected b=4.0, got b={b}"
                print("PASS: Get the value of a variable with start value in instantiated")
                fmu.setFloat64([vrs['b']], [9.0])
                b = fmu.getFloat64([vrs['b']], nValues=1)[0]
                assert b == 9.0, f"Expected b=9.0, got b={b}"
                print("PASS: Modification of a variable with start value in instantiated")
                fmu.enterInitializationMode(startTime=0.0)
                x = fmu.getFloat64([vrs['x']], nValues=3)
                np.testing.assert_allclose(
                    x,
                    [3.0, 10.0, 30.0],
                    rtol=1e-9,
                    atol=1e-10,
                    err_msg="Incorrect values of x, expected x = [3.0, 10.0, 30.0], got x = {x}",
                )
                print("PASS: Dependent variable recomputed after modification of dependency variable in instantiated")
                fmu.setFloat64([vrs["b"], vrs['g']], [1.0, 2.0, 3.0, 4.0])
                values = fmu.getFloat64([vrs["b"], vrs['g']], nValues=4)
                np.testing.assert_allclose(
                    values,
                    [1.0, 2.0, 3.0, 4.0],
                    rtol=1e-9,
                    atol=1e-10,
                    err_msg=f"Incorrect values of b and g: expected [1, 2, 3, 4], got {values}",
                )
                print("PASS: Multiple variables were written and read in one call")
                x = fmu.getFloat64([vrs['x']], nValues=3)
                np.testing.assert_allclose(
                    x,
                    [5.0, 2.0, 8.0],
                    rtol=1e-9,
                    atol=1e-10,
                    err_msg=f"Incorrect values of x, expected x = [5.0, 2.0, 8.0], got x = {x}",
                )
                print("PASS: Dependent variable recomputed after modification of dependency variable in initialization")

                # reset to instantiated
                fmu.reset()
                b = fmu.getFloat64([vrs['b']], nValues=1)[0]
                assert math.isclose(b, 4.0, rel_tol=1e-9, abs_tol=1e-10), f"Expected b=4.0, got b={b}"
                g = fmu.getFloat64([vrs['g']], nValues=3)
                np.testing.assert_allclose(
                    g,
                    [1.0, 2.0, 3.0],
                    rtol=1e-9,
                    atol=1e-10,
                    err_msg=f"Incorrect values of g, expected g = [1, 2, 3], got g = {g}",
                )
                fmu.enterInitializationMode(startTime=0.0)
                x = fmu.getFloat64([vrs['x']], nValues=3)
                np.testing.assert_allclose(
                    x,
                    [3.0, 5.0, 15.0],
                    rtol=1e-9,
                    atol=1e-10,
                    err_msg=f"Incorrect values of x, expected x = [3.0, 5.0, 15.0], got x = {x}",
                )
                print("PASS: Reset restored parameter values and dependent variable values")


            case "get_set_before_after_init":
                try:
                    x = fmu.getFloat64([vrs['x']], nValues=3)
                except FMICallException as error:
                    assert error.status == 3, (
                        f"Expected fmi3Error (3), received {error.status}"
                    )
                else:
                    raise AssertionError(
                        "Read a variable without start value in instantiated"
                    )
                print("PASS: Get function rejected for variable without start value in instantiated state")


                # reset to instantiated mode
                fmu.reset()
                try:
                    fmu.setFloat64([vrs['x']], [1,2,3])
                except FMICallException as error:
                    assert error.status == 3, (
                        f"Expected fmi3Error (3), received {error.status}"
                    )
                else:
                    raise AssertionError(
                        "Modify a variable without start value in instantiated state"
                    )
                print("PASS: Set function rejected for variable without start value in instantiated state")

                # reset to instantiated mode and enter in initialization
                fmu.reset()
                fmu.enterInitializationMode(startTime=0.0)

                x = fmu.getFloat64([vrs['x']], nValues=3)

                np.testing.assert_allclose(
                    x,
                    [3.0, 5.0, 15.0],
                    rtol=1e-9,
                    atol=1e-10,
                    err_msg=f"Incorrect values of x, expected x = [3.0, 5.0, 15.0], got x = {x}",
                )
                try:
                    fmu.setFloat64([vrs['x']], [1,2,3])
                except FMICallException as error:
                    assert error.status == 3, (
                        f"Expected fmi3Error (3), received {error.status}"
                    )
                else:
                    raise AssertionError(
                        "Modify a variable without start value in initialization mode"
                    )
                print("PASS: Set function rejected for variable without start value in initialization mode")
                
            case "set_in_step_mode":
                fmu.enterInitializationMode(startTime=0.0)
                fmu.exitInitializationMode()
                try:
                    fmu.setFloat64([vrs['b']], [1])
                except FMICallException as error:
                    assert error.status == 3, (
                        f"Expected fmi3Error (3), received {error.status}"
                    )
                else:
                    raise AssertionError(
                        "Modify a no-input variable in step mode"
                    )
                fmu.reset()
                fmu.enterInitializationMode(startTime=0.0)
                fmu.exitInitializationMode()
                try:
                    fmu.setFloat64([vrs['x']], [1,2,3])
                except FMICallException as error:
                    assert error.status == 3, (
                        f"Expected fmi3Error (3), received {error.status}"
                    )
                else:
                    raise AssertionError(
                        "Modify a no-input variable in step mode"
                    )
                    
                fmu.reset()
                fmu.enterInitializationMode(startTime=0.0)
                fmu.exitInitializationMode()
                try:
                    fmu.setFloat64([vrs['g']], [1,1,1])
                except FMICallException as error:
                    assert error.status == 3, (
                        f"Expected fmi3Error (3), received {error.status}"
                    )
                else:
                    raise AssertionError(
                        "Modify a no-input variable in step mode"
                    )
                print("PASS: Set function rejected for no-input variables in step mode")
                
            case "get_in_step_mode":
                fmu.enterInitializationMode(startTime=0.0)
                fmu.exitInitializationMode()
                values = fmu.getFloat64([vrs['b'],vrs['g'],vrs['x']], nValues=7)
                np.testing.assert_allclose(
                    values,
                    [4.0, 1.0, 2.0, 3.0, 3.0, 5.0, 15.0],
                    rtol=1e-9,
                    atol=1e-10,
                    err_msg="Incorrect variable values in StepMode",
                )
                print("PASS: Get function allowed for all the variables in step mode")
                fmu.doStep(
                    currentCommunicationPoint=0.0,
                    communicationStepSize=0.001
                )
                parameters = fmu.getFloat64([vrs['b'],vrs['g']], nValues=4)
                np.testing.assert_allclose(
                    parameters,
                    [4.0, 1.0, 2.0, 3.0],
                    rtol=1e-9,
                    atol=1e-10,
                    err_msg="Parameter variables changed during simulation",
                )
                print("PASS: Parameter variables unchanged after doStep")
                state = fmu.getFloat64([vrs['x']], nValues=3)
                print("PASS: Get function allowed for all the variables in step mode after doStep")
                
        
            case "get_in_terminated":
                fmu.enterInitializationMode(startTime=0.0)
                fmu.exitInitializationMode()
                fmu.terminate()
                b = fmu.getFloat64([vrs['b']], nValues=1)
                g = fmu.getFloat64([vrs['g']], nValues=3)
                x = fmu.getFloat64([vrs['x']], nValues=3)

                print("PASS: Get variables final value in terminated state is allowed")
                
            case "set_in_terminated":
                fmu.enterInitializationMode(startTime=0.0)
                fmu.exitInitializationMode()
                fmu.terminate()
                try:
                    fmu.setFloat64([vrs['b']], [1])
                except FMICallException as error:
                    assert error.status == 3, (
                        f"Expected fmi3Error (3), received {error.status}"
                    )
                else:
                    raise AssertionError(
                        "Modify a variable in terminated"
                    )
                print("PASS: Writing a variable in terminated is rejected")

            case "get_using_wrong_nValues":
                try:
                    b = fmu.getFloat64([vrs['b']], nValues=2)
                except FMICallException as error:
                    assert error.status == 3, (
                        f"Expected fmi3Error (3), received {error.status}"
                    )
                else:
                    raise AssertionError(
                        "Read a variable using nValues > variable size"
                    )
                print("PASS: Get function rejected for nValues larger than required")
                # reset
                fmu.reset()
                try:
                    values = fmu.getFloat64([vrs['b'],vrs['g']], nValues=3)
                except FMICallException as error:
                    assert error.status == 3, (
                        f"Expected fmi3Error (3), received {error.status}"
                    )
                else:
                    raise AssertionError(
                        "Read a variable using nValues < total variable sizes"
                    )
                print("PASS: Get function rejected for nValues smaller than required")
                
                
            case "set_using_wrong_nValues":
                try:
                    fmu.setFloat64([vrs['b']], [1,2])
                except FMICallException as error:
                    assert error.status == 3, (
                        f"Expected fmi3Error (3), received {error.status}"
                    )
                else:
                    raise AssertionError(
                        "Modify a variable using nValues > variable size"
                    )
                print("PASS: Set function rejected nValues larger than required")
                # reset
                fmu.reset()
                try:
                    fmu.setFloat64([vrs['b'],vrs['g']], [1])
                except FMICallException as error:
                    assert error.status == 3, (
                        f"Expected fmi3Error (3), received {error.status}"
                    )
                else:
                    raise AssertionError(
                        "Modify a variable using nValues < total variable sizes"
                    )
                print("PASS: Set function rejected for nValues smaller than required")

                
                
            case "get_set_using_unvalid_vr":
                invalid_vr = max(v.valueReference for v in md.modelVariables) + 1
                fmu.enterInitializationMode(startTime=0.0)
                try:
                    value = fmu.getFloat64([invalid_vr], nValues=1)
                except FMICallException as error:
                    assert error.status == 3, (
                        f"Expected fmi3Error (3), received {error.status}"
                    )
                else:
                    raise AssertionError(
                        "Get using a invalid value reference"
                    )
                print("PASS: Get function using invalid value reference rejected")
                fmu.reset()
                fmu.enterInitializationMode(startTime=0.0)
                try:
                    fmu.setFloat64([invalid_vr], [1])
                except FMICallException as error:
                    assert error.status == 3, (
                        f"Expected fmi3Error (3), received {error.status}"
                    )
                else:
                    raise AssertionError(
                        "Set using a invalid value reference"
                    )
                print("PASS: Set function using invalid value reference rejected")
                  
            case _:
                raise ValueError(f"Unknown test case: {case_name}")
                
    finally:
        try:
            if instantiated:
                fmu.freeInstance()
        finally:
            rmtree(directory)


if __name__ == "__main__":
    main()
