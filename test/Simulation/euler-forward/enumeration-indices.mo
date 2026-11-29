// RUN: marco %s --model=EnumerationIndices --solver=euler-forward -o %basename_t %link_flags -L %runtime_lib_dir -Wl,-rpath %runtime_lib_dir
// RUN: ./%basename_t --end-time=1 --time-step=0.5 --precision=6 | FileCheck %s

// CHECK: "time","w[1]","w[2]","x[1]","x[2]","x[3]","z"
// CHECK: 0.000000,2.000000,3.000000,1.000000,2.000000,3.000000,3.000000
// CHECK: 0.500000,2.000000,3.000000,1.000000,2.000000,3.000000,3.000000
// CHECK: 1.000000,2.000000,3.000000,1.000000,2.000000,3.000000,3.000000

model EnumerationIndices
	type Color = enumeration(red, green, blue);
	Real x[Color];
	Real z;
	Real w[2];
equation
	for c in {Color.red, Color.blue} loop
		x[c] = Integer(c) * 1.0;
	end for;
	x[Color.green] = 2;
	z = x[Color.blue];
	w = x[{Color.green, Color.blue}];
end EnumerationIndices;
