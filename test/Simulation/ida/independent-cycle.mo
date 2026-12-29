// RUN: marco %s --model=IndependentCycle --solver=ida -o %basename_t %link_flags -L %runtime_lib_dir -Wl,-rpath %runtime_lib_dir
// RUN: ./%basename_t --end-time=1 --time-step=0.1 --precision=3 | FileCheck %s

// The states do not depend on the cycle, which is therefore not handled by IDA.
// The system is at rest at the beginning, and thus IDA would otherwise start with
// a step that is too large for the fast growth of the variables of the cycle.

// CHECK: "time","a","b","x"
// CHECK: 0.000,0.000,0.000,0.000
// CHECK: 1.000,33333.334,16666.666,0.368

model IndependentCycle
	Real x(start = 0, fixed = true);
	Real a;
	Real b;
equation
	der(x) = time - x;
	a + b = 5e4 * time;
	a = 2 * b + 0.1 * sin(b * 1e-6);
end IndependentCycle;
