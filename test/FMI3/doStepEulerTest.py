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
    "constant_step_sizes",
    "variable_step_sizes",
    "different_startTime",
    "beyond_stopTime"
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
            case "constant_step_sizes":
                assert md.coSimulation.canHandleVariableCommunicationStepSize is True
                fmu.enterInitializationMode(startTime=0.0)
                fmu.exitInitializationMode()
                fmu.doStep(
                    currentCommunicationPoint=0.0,
                    communicationStepSize=0.001,
                )
                fmu.doStep(
                    currentCommunicationPoint=0.001,
                    communicationStepSize=0.001,
                )
                print("PASS: Constant communication step size accepted for Euler solver")

                fmu.terminate()
            
            case "variable_step_sizes":
                assert md.coSimulation.canHandleVariableCommunicationStepSize is True
                fmu.enterInitializationMode(startTime=0.0)
                fmu.exitInitializationMode()
                x_expected = np.array([3.0, 5.0, 15.0])
                g = fmu.getFloat64([vrs['g']], nValues=3)
                t = 0.0

                for h in [0.001, 0.002, 0.0005]:
                    fmu.doStep(
                        currentCommunicationPoint=t,
                        communicationStepSize=h,
                    )

                    x_expected += h * (g - x_expected)
                    t += h

                    np.testing.assert_allclose(
                        fmu.getFloat64([vrs["x"]], nValues=3),
                        x_expected,
                        rtol=1e-9,
                        atol=1e-10,
                    )

                print("PASS: Euler simulation supports variable communication step sizes")

                fmu.terminate()

            case "different_startTime":
                assert md.coSimulation.canHandleVariableCommunicationStepSize is True
                fmu.enterInitializationMode(startTime=0.1, stopTime=0.2)
                fmu.exitInitializationMode()
                try:
                    fmu.doStep(
                        currentCommunicationPoint=0.0,
                        communicationStepSize=0.1,
                    )
                except FMICallException as error:
                    assert error.status == 3, (
                        f"Expected fmi3Error (3), received {error.status}"
                    )
                else:
                    raise AssertionError(
                        "The first doStep call was accepted despite a currentCommunicationPoint different from startTime"
                    )
                print("PASS: First doStep call with a communication point different from startTime was rejected")

            case "beyond_stopTime":
                assert md.coSimulation.canHandleVariableCommunicationStepSize is True
                fmu.enterInitializationMode(startTime=0.0, stopTime=0.2)
                fmu.exitInitializationMode()
                fmu.doStep(
                    currentCommunicationPoint=0.0,
                    communicationStepSize=0.1,
                )
                fmu.doStep(
                    currentCommunicationPoint=0.1,
                    communicationStepSize=0.1,
                )
                try:
                    fmu.doStep(
                        currentCommunicationPoint=0.2,
                        communicationStepSize=0.1,
                    )
                except FMICallException as error:
                    assert error.status == 3, (
                        f"Expected fmi3Error (3), received {error.status}"
                    )
                else:
                    raise AssertionError(
                        "a step beyond stopTime is accepted"
                    )
                print("PASS: Steps reaching stopTime are accepted; a step beyond stopTime is rejected")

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
