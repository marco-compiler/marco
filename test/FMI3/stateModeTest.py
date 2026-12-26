import sys

from fmpy import extract, read_model_description
from fmpy.fmi3 import FMU3Slave
from fmpy.fmi1 import FMICallException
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
    "step_from_instantiated",
    "terminate_from_instantiated",
    "terminate_from_initialization",
    "doStep_from_instantiated",
    "doStep_from_initialization",
    "step_from_terminated",
    "reset_from_terminated",
    "initialization_from_initialization",
    "from_step",
    "reset_from_instantiated",
    "reset_from_initialization",
    "reset_from_step",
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
        
        def logger(instanceEnvironment, status, category, message):
            if status != 0:  # Ignore fmi3OK messages
                text = message.decode("utf-8") if message else ""
                print(f"[FMI status={status}] {text}")

        fmu.instantiate(loggingOn=False, logMessage=logger)
        instantiated = True

        match case_name:
            case "valid_sequence":
                fmu.enterInitializationMode(startTime=0.0)
                fmu.exitInitializationMode()
                # only in step mode can call doStep
                fmu.doStep(
                    currentCommunicationPoint=0.0,
                    communicationStepSize=0.001
                )
                print("PASS: Instantiated → InitializationMode → StepMode")
                fmu.terminate()
                expect_error(lambda:fmu.doStep(
                    currentCommunicationPoint=0.0,
                    communicationStepSize=0.001
                ), "doStep succeeded outside stepMode")
                print("PASS: Instantiated → InitializationMode → StepMode→ Terminated ")

            case "step_from_instantiated":
                expect_error(
                lambda: fmu.exitInitializationMode(), 
                "exitInitializationMode succeeded outside InitializationMode"
                )
                print("PASS: Invalid state transition rejected (ExitInitializationMode not in initialization mode)")
            case "terminate_from_instantiated":
                expect_error(
                lambda: fmu.terminate(), 
                "terminate succeeded outside StepMode"
                )
                print("PASS: Invalid state transition rejected (Terminate not in StepMode)")
            case "terminate_from_initialization":
                fmu.enterInitializationMode(startTime=0.0)
                expect_error(
                lambda: fmu.terminate(), 
                "terminate succeeded outside StepMode"
                )
                print("PASS: Invalid state transition rejected (Terminate not in initialization mode)")
            

            case "doStep_from_instantiated":
                expect_error(
                lambda: fmu.doStep(
                    currentCommunicationPoint=0.0,
                    communicationStepSize=0.001
                ), 
                "doStep succeeded outside StepMode"
                )
                print("PASS: Invalid state operation rejected (doStep from instantiated)")
                
            case "doStep_from_initialization":
                fmu.enterInitializationMode(startTime=0.0)
                expect_error(
                lambda: fmu.doStep(
                    currentCommunicationPoint=0.0,
                    communicationStepSize=0.001
                ), 
                "doStep succeeded outside StepMode"
                )
                print("PASS: Invalid state operation rejected (doStep from initialization mode)")

            case "step_from_terminated":
                fmu.enterInitializationMode(startTime=0.0)
                fmu.exitInitializationMode()
                fmu.terminate()
                expect_error(
                lambda: fmu.exitInitializationMode(), 
                "A terminated instance entered initialization mode"
                )
                print("PASS: Exiting InitializationMode from Terminated was rejected")

            case "reset_from_terminated":
                fmu.enterInitializationMode(startTime=0.0)
                fmu.exitInitializationMode()
                fmu.terminate()
                expect_error(
                lambda: fmu.enterInitializationMode(startTime=0.0), 
                "A terminated instance entered initialization mode"
                )
                print("PASS: Entering InitializationMode from Terminated was rejected")
                fmu.reset()
                fmu.enterInitializationMode(startTime=0.0)
                fmu.exitInitializationMode()
                print("PASS: Reset from Terminated followed by successful reinitialization")
                
            case "initialization_from_initialization":
                fmu.enterInitializationMode(startTime=0.0)
                expect_error(
                lambda: fmu.enterInitializationMode(startTime=0.0), 
                "enterInitializationMode when already in initialization mode"
                )
                print("PASS: Re-entering InitializationMode from initialization mode rejected")
            case "from_step":
                fmu.enterInitializationMode(startTime=0.0)
                fmu.exitInitializationMode()
                expect_error(
                lambda: fmu.enterInitializationMode(startTime=0.0), 
                "enterInitializationMode succeeded from step mode"
                )
                print("PASS: Entering InitializationMode from step mode rejected")
                #reset to instantiated
                fmu.reset()
                fmu.enterInitializationMode(startTime=0.0)
                fmu.exitInitializationMode()
                expect_error(
                lambda: fmu.exitInitializationMode(), 
                "exitInitializationMode succeeded from step mode"
                )
                print("PASS: Calling exitInitializationMode from StepMode was rejected")
            case "reset_from_instantiated":
                fmu.reset()
                fmu.enterInitializationMode(startTime=0.0)
                fmu.exitInitializationMode()
                fmu.doStep(
                    currentCommunicationPoint=0.0,
                    communicationStepSize=0.0001,
                )
                print("PASS: Reset from Instantiated followed by initialization and simulation")
                
            case "reset_from_initialization":
                fmu.enterInitializationMode(startTime=0.0)
                fmu.reset()
                fmu.enterInitializationMode(startTime=0.0)
                fmu.exitInitializationMode()
                print("PASS: Reset from initialization mode followed by a reinitialization")
                
            case "reset_from_step":
                fmu.enterInitializationMode(startTime=0.0)
                fmu.exitInitializationMode()
                fmu.doStep(
                    currentCommunicationPoint=0.0,
                    communicationStepSize=0.0001,
                )
                fmu.reset()
                fmu.enterInitializationMode(startTime=0.0)
                fmu.exitInitializationMode()
                fmu.doStep(
                    currentCommunicationPoint=0.0,
                    communicationStepSize=0.0001,
                )
                print("PASS: Reset from StepMode followed by reinitialization and simulation")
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
