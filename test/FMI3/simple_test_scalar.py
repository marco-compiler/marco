import sys
import ctypes
import os

def loadModel(modelPath):
    lib_path = os.path.abspath(modelPath)
    model = ctypes.CDLL(lib_path)
    model.FMI3.argtypes = None
    model.FMI3.restype = ctypes.c_bool
    model.getInstantiationToken.argtypes = None
    model.getInstantiationToken.restype = ctypes.c_char_p
    model.getFloatVariableValue.argtypes = [
        ctypes.c_int64,                 
        ctypes.POINTER(ctypes.c_double), 
        ctypes.POINTER(ctypes.c_double), 
        ctypes.c_int64,                  # Offset
        ctypes.c_int64,                  # Size
        ctypes.c_int64                   # Stride
    ]
    model.getFloatVariableValue.restype = ctypes.c_bool
    model.setFloatVariableValue.argtypes = [
        ctypes.c_int64,                 
        ctypes.POINTER(ctypes.c_double), 
        ctypes.POINTER(ctypes.c_double), 
        ctypes.c_int64,                  # Offset
        ctypes.c_int64,                  # Size
        ctypes.c_int64                   # Stride
    ]   
    model.setFloatVariableValue.restype = ctypes.c_bool
    return model

so_file = sys.argv[1]
model = loadModel(so_file)

print("Calling FMI3()")
print(model.FMI3())

print("Calling getInstantiationToken()")
print(model.getInstantiationToken())

DoubleArray = ctypes.c_double * 1
value = DoubleArray(1)
print("Calling init()")
model.init()

# Get a float variable(vr=1) in value
print(f"Calling getFloatVariableValue(1, value)")
print(model.getFloatVariableValue(1, value, value, 0, 1, 1))
print(f"(1): [{value[0]}]")
new_value = DoubleArray(2)

# Set a float variable(vr=1) to 2.0
print(f"Calling setFloatVariableValue(1, new_value)")
print(model.setFloatVariableValue(1, new_value, new_value, 0, 1, 1))
print(f"Calling getFloatVariableValue(1, value)")
print(model.getFloatVariableValue(1, value, value, 0, 1, 1))
print(f"(1): [{value[0]}]")


# Get and Set a non-existent variable(vr=3)
print(f"Calling getFloatVariableValue(3, value)")
print(model.getFloatVariableValue(3, value, value, 0, 1, 1))
new_value = DoubleArray(3)
print(f"Calling setFloatVariableValue(3, new_value)")
print(model.setFloatVariableValue(3, new_value, new_value, 0, 1, 1))
print(f"Calling getFloatVariableValue(1, value)")
print(model.getFloatVariableValue(1, value, value, 0, 1, 1))
print(f"(1): [{value[0]}]")