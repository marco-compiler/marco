// RUN: marco %s --model=Junction.Node --solver=ida -o %basename_t %link_flags -L %runtime_lib_dir -Wl,-rpath %runtime_lib_dir
// RUN: ./%basename_t --end-time=1 --time-step=1 --precision=2 | FileCheck %s

// COM: Junction of an array of connectors, whose last current is given by the
// COM: zero-sum equation of the junction.

// CHECK: "time","x.n.i[1]","x.n.i[2]","x.n.i[3]","x.n.v[1]","x.n.v[2]","x.n.v[3]"
// CHECK-NEXT: 0.00,1.00,2.00,-3.00,0.00,0.00,0.00
// CHECK-NEXT: 1.00,2.00,4.00,-6.00,0.00,0.00,0.00

package Junction
  connector Pin
    Real v;
    flow Real i;
  end Pin;

  model Terminal
    Pin n;
  end Terminal;

  model Node
    Terminal x[3];
  equation
    x[1].n.i = time + 1;
    x[2].n.i = 2 * time + 2;
    x[3].n.v = 0;

    for k in 1:2 loop
      connect(x[k].n, x[k + 1].n);
    end for;
  end Node;
end Junction;
