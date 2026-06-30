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
    model.getIntegerVariableValue.argtypes = [
        ctypes.c_int64,                 
        ctypes.POINTER(ctypes.c_int64), 
        ctypes.POINTER(ctypes.c_int64), 
        ctypes.c_int64,                  # Offset
        ctypes.c_int64,                  # Size
        ctypes.c_int64                   # Stride
    ]
    model.getIntegerVariableValue.restype = ctypes.c_bool
    model.setIntegerVariableValue.argtypes = [
        ctypes.c_int64,                 
        ctypes.POINTER(ctypes.c_int64), 
        ctypes.POINTER(ctypes.c_int64), 
        ctypes.c_int64,                  # Offset
        ctypes.c_int64,                  # Size
        ctypes.c_int64                   # Stride
    ]   
    model.setIntegerVariableValue.restype = ctypes.c_bool
    return model

so_file = sys.argv[1]
model = loadModel(so_file)

print("Calling FMI3()")
print(model.FMI3())

print("Calling getInstantiationToken()")
print(model.getInstantiationToken())

IntegerArray = ctypes.c_int64 * 1
n = IntegerArray(1)
DoubleArray = ctypes.c_double * 2
x0 = DoubleArray(1, 1)
print("Calling init()")
model.init()
model.solveICModel()

# Get Integer Variable n (vr = 1)
print(f"Calling getIntegerVariableValue(1, n)")
print(model.getIntegerVariableValue(1, n, n, 0, 1, 1))
print(f"(1): {n[0]}")
# Set Integer Variable n (vr = 1) to 2
new_n = IntegerArray(1)
print(f"Calling setIntegerVariableValue(1, new_n)")
print(model.setIntegerVariableValue(1, new_n, new_n, 0, 1, 1))
print(f"Calling getIntegerVariableValue(1, n)")
print(model.getIntegerVariableValue(1, n, n, 0, 1, 1))
print(f"(1): {n[0]}")

# Get Float Array Variable x0 (vr = 2)
print(f"Calling getFloatVariableValue(2, x0)")
print(model.getFloatVariableValue(2, x0, x0, 0, 2, 1))
print(f"(2): [{x0[0]}, {x0[1]}]")

# Set Float Array Variable x0 (vr = 2) to [5, 6]
new_value = DoubleArray(5, 6)
print(f"Calling setFloatVariableValue(2, new_value)")
print(model.setFloatVariableValue(2, new_value, new_value, 0, 2, 1))
print(f"Calling getFloatVariableValue(2, x0)")
print(model.getFloatVariableValue(2, x0, x0, 0, 0, 1))
print(f"(2): [{x0[0]}, {x0[1]}]")