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
    "initialization_FMUState_with_get",
    "initialization_FMUState_without_get",
    "step_mode_FMUState",
    "restore_to_initialization",
    "restore_from_terminated",
    "restore_from_initialization_to_step_mode"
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
            case "initialization_FMUState_with_get":
                fmu.enterInitializationMode(startTime=0.0)
                fmu.setFloat64([vrs['b'],vrs['g']], [1, 2, 3, 4])
                values = fmu.getFloat64([vrs['b'],vrs['g'],vrs['x']], nValues=7)

                # Check values before saving FMUState
                np.testing.assert_allclose(
                    values,
                    [1, 2, 3, 4, 5, 2, 8],
                    rtol=1e-9,
                    atol=1e-10,
                    err_msg=f"Incorrect values of x, expected x = [1, 2, 3, 4, 5, 2, 8]",
                )
                saved = fmu.getFMUState();
                fmu.setFloat64([vrs['b'],vrs['g']], [0,0,0,0])

                # variables correclty modified
                np.testing.assert_allclose(
                    fmu.getFloat64([vrs['b'],vrs['g'],vrs['x']], nValues=7),
                    [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                    rtol=1e-9,
                    atol=1e-10,
                    err_msg=f"Incorrect values of x, expected x = [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]",
                )

                # set saved state
                fmu.setFMUState(saved)
                np.testing.assert_allclose(
                    fmu.getFloat64([vrs['b'],vrs['g'],vrs['x']], nValues=7),
                    values,
                    rtol=1e-9,
                    atol=1e-10,
                    err_msg=f"Incorrect values of x, expected x = {values}",
                )
                fmu.freeFMUState(saved)
                print("PASS: Parameters and dependent variables restored in initialization mode with get before getFMUState")
                
            case "initialization_FMUState_without_get":
                fmu.enterInitializationMode(startTime=0.0)
                fmu.setFloat64([vrs['b'],vrs['g']], [1, 2, 3, 4])

                saved = fmu.getFMUState();
                fmu.setFloat64([vrs['b'],vrs['g']], [0,0,0,0])

                # variables correclty modified
                np.testing.assert_allclose(
                    fmu.getFloat64([vrs['b'],vrs['g'],vrs['x']], nValues=7),
                    [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                    rtol=1e-9,
                    atol=1e-10,
                    err_msg=f"Incorrect values of x, expected x = [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]",
                )

                # set saved state
                fmu.setFMUState(saved)
                np.testing.assert_allclose(
                    fmu.getFloat64([vrs['b'],vrs['g'],vrs['x']], nValues=7),
                    [1, 2, 3, 4, 5, 2, 8],
                    rtol=1e-9,
                    atol=1e-10,
                    err_msg=f"Incorrect restored values, expected x = [1, 2, 3, 4, 5, 2, 8]",
                )
                fmu.freeFMUState(saved)
                print("PASS: Parameters and dependent variables restored in initialization mode without get before getFMUState")
                
            case "step_mode_FMUState":
                fmu.enterInitializationMode(startTime=0.0)
                fmu.exitInitializationMode()
                fmu.doStep(
                    currentCommunicationPoint=0.0,
                    communicationStepSize=0.001,
                )
                values_step_1 = fmu.getFloat64([vrs['b'],vrs['g'],vrs['x']], nValues=7)

                saved = fmu.getFMUState();
                # store the values of next 2 steps
                fmu.doStep(
                    currentCommunicationPoint=0.001,
                    communicationStepSize=0.001,
                )
                values_step_2 = fmu.getFloat64([vrs['b'],vrs['g'],vrs['x']], nValues=7)
                fmu.doStep(
                    currentCommunicationPoint=0.002,
                    communicationStepSize=0.001,
                )
                values_step_3 = fmu.getFloat64([vrs['b'],vrs['g'],vrs['x']], nValues=7)

                # restore FMUState
                fmu.setFMUState(saved)

                np.testing.assert_allclose(
                    fmu.getFloat64([vrs['b'],vrs['g'],vrs['x']], nValues=7),
                    values_step_1,
                    rtol=1e-9,
                    atol=1e-10,
                    err_msg=f"Incorrect values of b,g,x, expected values = {values_step_1}",
                )
                fmu.doStep(
                    currentCommunicationPoint=0.001,
                    communicationStepSize=0.001,
                )
                np.testing.assert_allclose(
                    fmu.getFloat64([vrs['b'],vrs['g'],vrs['x']], nValues=7),
                    values_step_2,
                    rtol=1e-9,
                    atol=1e-10,
                    err_msg=f"Incorrect values of b,g,x, expected values = {values_step_2}",
                )
                fmu.doStep(
                    currentCommunicationPoint=0.002,
                    communicationStepSize=0.001,
                )
                np.testing.assert_allclose(
                    fmu.getFloat64([vrs['b'],vrs['g'],vrs['x']], nValues=7),
                    values_step_3,
                    rtol=1e-9,
                    atol=1e-10,
                    err_msg=f"Incorrect values of b,g,x, expected values = {values_step_3}",
                )

                fmu.freeFMUState(saved)
                print("PASS: Restored values and replayed simulation results match within tolerance")


                fmu.terminate()
                
            case "restore_to_initialization":
                fmu.enterInitializationMode(startTime=0.0)
                fmu.setFloat64([vrs['b']], [0])
                # save FMUState
                saved = fmu.getFMUState()
                fmu.exitInitializationMode()
                fmu.doStep(
                    currentCommunicationPoint=0.0,
                    communicationStepSize=0.001,
                )
                values_step_1 = fmu.getFloat64([vrs['b'],vrs['g'],vrs['x']], nValues=7)
                # restore FMUState
                fmu.setFMUState(saved)

                # instance in initialization mode with b = 0
                np.testing.assert_allclose(
                    fmu.getFloat64([vrs['b'],vrs['g'],vrs['x']], nValues=7),
                    [0,1,2,3,3,1,3],
                    rtol=1e-9,
                    atol=1e-10,
                    err_msg=f"Incorrect values of b,g,x, expected values = [0,1,2,3,3,1,3]"
                )
                fmu.exitInitializationMode()

                fmu.freeFMUState(saved)
                print("PASS: Successfully restored from Step mode to Initialization mode")
                fmu.doStep(
                    currentCommunicationPoint=0.0,
                    communicationStepSize=0.001,
                )

                x = fmu.getFloat64([vrs["x"]], nValues=3)
                np.testing.assert_allclose(
                    x,
                    values_step_1[4:],
                    rtol=1e-9,
                    atol=1e-10,
                )
                print("PASS: Simulation resumed after restoration and saved state release")

                fmu.terminate()
                
            case "restore_from_terminated":
                fmu.enterInitializationMode(startTime=0.0)
                fmu.exitInitializationMode()
                fmu.doStep(
                    currentCommunicationPoint=0.0,
                    communicationStepSize=0.001,
                )
                values_step_1 = fmu.getFloat64([vrs['b'], vrs['g'], vrs['x']], nValues=7);
                # save FMUState
                saved = fmu.getFMUState()

                fmu.doStep(
                    currentCommunicationPoint=0.001,
                    communicationStepSize=0.001,
                )
                values_step_2 = fmu.getFloat64([vrs['b'], vrs['g'], vrs['x']], nValues=7);

                fmu.terminate()

                # restore FMUState
                fmu.setFMUState(saved)
                fmu.freeFMUState(saved)
                np.testing.assert_allclose(
                    fmu.getFloat64([vrs['b'], vrs['g'], vrs['x']], nValues=7),
                    values_step_1,
                    rtol=1e-9,
                    atol=1e-10,
                )
                fmu.doStep(
                    currentCommunicationPoint=0.001,
                    communicationStepSize=0.001,
                )
                np.testing.assert_allclose(
                    fmu.getFloat64([vrs['b'], vrs['g'], vrs['x']], nValues=7),
                    values_step_2,
                    rtol=1e-9,
                    atol=1e-10,
                )
                print("PASS: Successfully restored from terminated mode and simulation resumed")

                fmu.terminate()
                
                
            case "restore_from_initialization_to_step_mode":
                fmu.enterInitializationMode(startTime=0.0)
                fmu.exitInitializationMode()
                fmu.doStep(
                    currentCommunicationPoint=0.0,
                    communicationStepSize=0.001,
                )
                values_step_1 = fmu.getFloat64([vrs['b'], vrs['g'], vrs['x']], nValues=7);
                # save FMUState
                saved = fmu.getFMUState()
                fmu.doStep(
                    currentCommunicationPoint=0.001,
                    communicationStepSize=0.001,
                )
                values_step_2 = fmu.getFloat64([vrs['b'], vrs['g'], vrs['x']], nValues=7);
                fmu.reset()
                fmu.enterInitializationMode(startTime = 2.0)
                np.testing.assert_allclose(
                    fmu.getFloat64([vrs['b'], vrs['g'], vrs['x']], nValues=7),
                    [4, 1,2,3, 3,5,15],
                    rtol=1e-9,
                    atol=1e-10,
                )

                # restore FMUState
                fmu.setFMUState(saved)
                fmu.freeFMUState(saved)
                np.testing.assert_allclose(
                    fmu.getFloat64([vrs['b'], vrs['g'], vrs['x']], nValues=7),
                    values_step_1,
                    rtol=1e-9,
                    atol=1e-10,
                )
                fmu.doStep(
                    currentCommunicationPoint=0.001,
                    communicationStepSize=0.001,
                )
                np.testing.assert_allclose(
                    fmu.getFloat64([vrs['b'], vrs['g'], vrs['x']], nValues=7),
                    values_step_2,
                    rtol=1e-9,
                    atol=1e-10,
                )
                print("PASS: Successfully restored from initialization mode to step mode")

                fmu.terminate()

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
