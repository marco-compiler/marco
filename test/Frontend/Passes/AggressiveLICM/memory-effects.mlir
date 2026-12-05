// RUN: marco-opt %s --split-input-file --aggressive-licm | FileCheck %s

// COM: The memory read is written within the loop.

// CHECK-LABEL: @ReadOfWrittenMemory
// CHECK:       scf.for
// CHECK:           memref.load
// CHECK:           memref.store

func.func @ReadOfWrittenMemory(%m: memref<f64>, %x: f64) {
    %zero = arith.constant 0 : index
    %one = arith.constant 1 : index
    %ten = arith.constant 10 : index

    scf.for %i = %zero to %ten step %one {
        %val = memref.load %m[] : memref<f64>
        %sum = arith.addf %val, %x : f64
        memref.store %sum, %m[] : memref<f64>
    }

    func.return
}

// -----

// COM: The condition of the loop depends on what the loop writes.

// CHECK-LABEL: @ConditionOnWrittenMemory
// CHECK:       scf.while
// CHECK:           memref.load
// CHECK:           scf.condition

func.func @ConditionOnWrittenMemory(%m: memref<index>) {
    %one = arith.constant 1 : index
    %five = arith.constant 5 : index

    scf.while : () -> () {
        %val = memref.load %m[] : memref<index>
        %cond = arith.cmpi sle, %val, %five : index
        scf.condition(%cond)
    } do {
        %val = memref.load %m[] : memref<index>
        %next = arith.addi %val, %one : index
        memref.store %next, %m[] : memref<index>
        scf.yield
    }

    func.return
}

// -----

// COM: The written memory may be the one that is read.

// CHECK-LABEL: @ReadOfAliasedMemory
// CHECK:       scf.for
// CHECK:           memref.load

func.func @ReadOfAliasedMemory(%a: memref<f64>, %b: memref<f64>, %x: f64) {
    %zero = arith.constant 0 : index
    %one = arith.constant 1 : index
    %ten = arith.constant 10 : index

    scf.for %i = %zero to %ten step %one {
        %val = memref.load %a[] : memref<f64>
        %sum = arith.addf %val, %x : f64
        memref.store %sum, %b[] : memref<f64>
    }

    func.return
}

// -----

// COM: The called function may write anywhere.

// CHECK-LABEL: @ReadWithUnknownWrites
// CHECK:       scf.for
// CHECK:           func.call @f
// CHECK:           memref.load

func.func private @f()
func.func private @use(f64)

func.func @ReadWithUnknownWrites(%m: memref<f64>) {
    %zero = arith.constant 0 : index
    %one = arith.constant 1 : index
    %ten = arith.constant 10 : index

    scf.for %i = %zero to %ten step %one {
        func.call @f() : () -> ()
        %val = memref.load %m[] : memref<f64>
        func.call @use(%val) : (f64) -> ()
    }

    func.return
}

// -----

// COM: The loop may have no iterations, and the index be out of bounds.

// CHECK-LABEL: @ReadInLoopWithoutIterations
// CHECK:       scf.for
// CHECK:           memref.load

func.func @ReadInLoopWithoutIterations(%m: memref<?xf64>, %n: index) {
    %zero = arith.constant 0 : index
    %one = arith.constant 1 : index
    %out = memref.alloca() : memref<f64>

    scf.for %i = %zero to %n step %one {
        %val = memref.load %m[%n] : memref<?xf64>
        memref.store %val, %out[] : memref<f64>
    }

    func.return
}

// -----

// CHECK-LABEL: @FreedAllocation
// CHECK:       scf.for
// CHECK:           memref.alloc()
// CHECK:           memref.store
// CHECK:           memref.dealloc

func.func @FreedAllocation(%x: f64) {
    %zero = arith.constant 0 : index
    %one = arith.constant 1 : index
    %ten = arith.constant 10 : index

    scf.for %i = %zero to %ten step %one {
        %buffer = memref.alloc() : memref<f64>
        memref.store %x, %buffer[] : memref<f64>
        memref.dealloc %buffer : memref<f64>
    }

    func.return
}

// -----

// COM: Each iteration needs its own buffer.

// CHECK-LABEL: @StoredAllocation
// CHECK:       scf.for
// CHECK:           memref.alloc()
// CHECK:           memref.store

func.func @StoredAllocation(%buffers: memref<10xmemref<f64>>) {
    %zero = arith.constant 0 : index
    %one = arith.constant 1 : index
    %ten = arith.constant 10 : index

    scf.for %i = %zero to %ten step %one {
        %buffer = memref.alloc() : memref<f64>
        memref.store %buffer, %buffers[%i] : memref<10xmemref<f64>>
    }

    func.return
}

// -----

// CHECK-LABEL: @ReadOfUnmodifiedMemory
// CHECK:       memref.load
// CHECK:       scf.for

func.func @ReadOfUnmodifiedMemory(%m: memref<f64>) {
    %zero = arith.constant 0 : index
    %one = arith.constant 1 : index
    %ten = arith.constant 10 : index
    %out = memref.alloca() : memref<10xf64>
    %other = memref.alloca() : memref<f64>

    scf.for %i = %zero to %ten step %one {
        %val = memref.load %other[] : memref<f64>
        memref.store %val, %out[%i] : memref<10xf64>
    }

    func.return
}
