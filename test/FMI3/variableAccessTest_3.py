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
    "constant_get_set",
    "local_start_get_set"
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
            case "constant_get_set":
                gain = fmu.getFloat64([vrs["gain"]], nValues=1);
                assert gain[0] == 2.0, f"Expected gain=2.0, got {gain[0]}"
                print("Pass: Read constant variable in instantiated")
                expect_error(lambda: fmu.setFloat64([vrs['gain']], [1]), "Modify a constant variable in instatiated")
                print("Pass: Set function rejected for constant variable in instantiated")
                fmu.reset()
                fmu.enterInitializationMode(startTime=0.0)
                expect_error(lambda: fmu.setFloat64([vrs['gain']], [1]), "Modify a constant variable in initialization mode")
                print("Pass: Set function rejected for constant variable in initialization mode")
                fmu.reset()
                fmu.enterInitializationMode(startTime=0.0)
                fmu.exitInitializationMode()
                expect_error(lambda: fmu.setFloat64([vrs['gain']], [1]), "Modify a constant variable in step mode")
                print("Pass: Set function rejected for constant variable in step mode")

            case "local_start_get_set":
                x = fmu.getFloat64([vrs["x"]], nValues=1);
                assert x[0] == 1.0, f"Expected x=1.0, got {x[0]}"
                print("Pass: Read local variable with start value in instantiated")
                fmu.setFloat64([vrs['x']], [2])
                x = fmu.getFloat64([vrs["x"]], nValues=1);
                assert x[0] == 2.0, f"Expected x=2.0, got {x[0]}"
                print("Pass: Modify local variable with start value in instantiated")

                fmu.enterInitializationMode(startTime=0.0)
                x = fmu.getFloat64([vrs["x"]], nValues=1);
                assert x[0] == 2.0, f"Expected x=2.0, got {x[0]}"
                print("Pass: Modified local start value preserved when entering Initialization mode")
                fmu.setFloat64([vrs['x']], [3])
                x = fmu.getFloat64([vrs["x"]], nValues=1);
                assert x[0] == 3.0
                print("Pass: Modify local variable with start value in initialization mode")
                fmu.exitInitializationMode()
                x = fmu.getFloat64([vrs["x"]], nValues=1);
                assert x[0] == 3.0
                print("Pass: Modified local start value preserved when entering Step mode")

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
