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
    "valid_get_set",
    "input_get_set_in_step",
    "doStep_after_set_parameters",
    "parameter_set_in_step"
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
            case "valid_get_set":
                # Read default parameter values
                count = fmu.getInt64([vrs["count"]])[0]
                enabled = fmu.getBoolean([vrs["enabled"]])[0]

                assert count == 3, f"Expected count=3, got {count}"
                assert bool(enabled), f"Expected enabled=True, got {enabled}"

                print("PASS: Integer and Boolean default values read correctly")

                # Modify parameters in Instantiated
                fmu.setInt64([vrs["count"]], [7])
                fmu.setBoolean([vrs["enabled"]], [False])

                assert fmu.getInt64([vrs["count"]])[0] == 7
                assert not bool(fmu.getBoolean([vrs["enabled"]])[0])

                print("PASS: Integer and Boolean parameters modified in Instantiated")

                # Modify parameters in InitializationMode
                fmu.enterInitializationMode(startTime=0.0)

                fmu.setInt64([vrs["count"]], [5])
                fmu.setBoolean([vrs["enabled"]], [True])

                assert fmu.getInt64([vrs["count"]])[0] == 5
                assert bool(fmu.getBoolean([vrs["enabled"]])[0])

                print("PASS: Integer and Boolean parameters modified in InitializationMode")

                # Check reset restores defaults
                fmu.reset()

                assert fmu.getInt64([vrs["count"]])[0] == 3
                assert bool(fmu.getBoolean([vrs["enabled"]])[0])

                print("PASS: Reset restored Integer and Boolean default values")

            case "input_get_set_in_step":
                fmu.enterInitializationMode(startTime=0.0)
                fmu.exitInitializationMode()
                fmu.setFloat64([vrs["u"]], [2.0])
                fmu.doStep(
                    currentCommunicationPoint=0.0,
                    communicationStepSize=0.1,
                )

                values = fmu.getFloat64([vrs["u"], vrs["x"]], nValues=2)
                np.testing.assert_allclose(values, [2.0, 0.2], rtol=1e-9, atol=1e-10)
                print("PASS: Input changes are applied in the first simulation step")
                # After the first step: t = 0.1, x = 0.2
                fmu.setFloat64([vrs["u"]], [-1.0])
                fmu.doStep(
                    currentCommunicationPoint=0.1,
                    communicationStepSize=0.1,
                )

                values = fmu.getFloat64([vrs["u"], vrs["x"]], nValues=2)
                np.testing.assert_allclose(values, [-1.0, 0.1], rtol=1e-9, atol=1e-10)

                print("PASS: Input changes are applied in the next simulation step")

                fmu.terminate()

            case "doStep_after_set_parameters":
                # Modify parameters in InitializationMode
                fmu.enterInitializationMode(startTime=0.0)

                fmu.setInt64([vrs["count"]], [5])
                fmu.setBoolean([vrs["enabled"]], [False])
                fmu.exitInitializationMode()
                fmu.doStep(
                    currentCommunicationPoint=0.0,
                    communicationStepSize=0.1
                )
                y = fmu.getFloat64([vrs["y"]], nValues=1)
                np.testing.assert_allclose(y, [0.0], rtol=1e-9, atol=1e-10)

                print("PASS: Output is zero after a simulation step when enabled is false ")
                fmu.reset()
                fmu.enterInitializationMode(startTime=0.0)

                fmu.setInt64([vrs["count"]], [5])
                fmu.exitInitializationMode()
                fmu.doStep(
                    currentCommunicationPoint=0.0,
                    communicationStepSize=0.1
                )
                y = fmu.getFloat64([vrs["y"]], nValues=1)
                np.testing.assert_allclose(y, [0.5], rtol=1e-9, atol=1e-10)
                print("PASS: Output is changed according to count value ")

            case "parameter_set_in_step":
                # Modify parameters in InitializationMode
                fmu.enterInitializationMode(startTime=0.0)
                fmu.exitInitializationMode()

                try:
                    fmu.setBoolean([vrs["enabled"]], [False])
                except FMICallException as error:
                    assert error.status == 3, (
                        f"Expected fmi3Error (3), received {error.status}"
                    )
                else:
                    raise AssertionError(
                        "Modify a fixed parameter during step mode"
                    )

                fmu.reset()
                fmu.enterInitializationMode(startTime=0.0)
                fmu.exitInitializationMode()
                try:
                    fmu.setInt64([vrs["count"]], [5])
                except FMICallException as error:
                    assert error.status == 3, (
                        f"Expected fmi3Error (3), received {error.status}"
                    )
                else:
                    raise AssertionError(
                        "Modify a fixed parameter during step mode"
                    )

                print("PASS: Set function rejected for fixed parameters in step mode")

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
