#ifndef MARCO_FRONTEND_PASSES_TD
#define MARCO_FRONTEND_PASSES_TD

include "mlir/Pass/PassBase.td"

def AggressiveLICMPass : Pass<"aggressive-licm">
{
    let summary = "Move loop-invariant code out of loop bodies.";

    let description = [{
        Perform LICM in a more aggressive way if compared to the upstream pass.
        In addition to the operations without effects, it hoists:

        - Reads of memory that is not written or freed within the loop.
        - Allocations that are not freed within the loop and don't outlive
          their iteration, so that all the iterations share the same buffer.

        Operations that are not speculatable are hoisted only out of loops
        known to run at least once, except for allocations of static size.
    }];

    let constructor = "marco::frontend::createAggressiveLICMPass()";
}

def HeapFunctionsReplacementPass
    : Pass<"heap-functions-replacement", "mlir::ModuleOp">
{
    let summary = "Replace heap management functions with custom ones.";

    let description = [{
        Replace heap management functions (malloc, free) with custom ones
        living inside the runtime library.
    }];

    let dependentDialects = [
        "mlir::LLVM::LLVMDialect",
    ];

    let constructor = "marco::frontend::createHeapFunctionsReplacementPass()";
}

#endif // MARCO_FRONTEND_PASSES_TD
