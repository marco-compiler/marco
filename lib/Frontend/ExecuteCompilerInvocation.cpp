#include "marco/Frontend/CompilerInstance.h"
#include "marco/Frontend/FrontendActions.h"
#include "mlir/IR/AsmState.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Pass/PassManager.h"
#include "clang/Driver/Options.h"
#include "llvm/Support/CommandLine.h"

using namespace ::marco::frontend;
using namespace clang::driver;

static std::unique_ptr<FrontendAction>
createFrontendBaseAction(CompilerInstance &ci) {
  ActionKind action = ci.getFrontendOptions().programAction;

  switch (action) {
  case InitOnly:
    return std::make_unique<InitOnlyAction>();

  case EmitAST:
    return std::make_unique<EmitASTAction>();

  case EmitMLIRModelica:
    return std::make_unique<EmitMLIRModelicaAction>();

  case EmitMLIRBaseModelica:
    return std::make_unique<EmitMLIRBaseModelicaAction>();

  case EmitMLIRLLVM:
    return std::make_unique<EmitMLIRLLVMAction>();

  case EmitLLVMIR:
    return std::make_unique<EmitLLVMIRAction>();

  case EmitLLVMBitcode:
    return std::make_unique<EmitBitcodeAction>();

  case EmitAssembly:
    return std::make_unique<EmitAssemblyAction>();

  case EmitObject:
    return std::make_unique<EmitObjAction>();

  default:
    break;
  }

  llvm_unreachable("Invalid program action");
  return nullptr;
}

namespace marco::frontend {
std::unique_ptr<FrontendAction> createFrontendAction(CompilerInstance &ci) {
  // Create the underlying action.
  std::unique_ptr<FrontendAction> act = createFrontendBaseAction(ci);

  if (!act) {
    return nullptr;
  }

  return act;
}

bool executeCompilerInvocation(CompilerInstance *ci) {
  // Honor --help.
  if (ci->getFrontendOptions().showHelp) {
    getDriverOptTable().printHelp(
        llvm::outs(), "marco -mc1 [options] file...", "MARCO frontend",
        llvm::opt::DriverFlag::HelpHidden, false,
        llvm::opt::Visibility(clang::driver::options::MC1Option));

    return true;
  }

  // Honor --version.
  if (ci->getFrontendOptions().showVersion) {
    llvm::outs() << "MARCO frontend\n";

#ifdef MARCO_VERSION
    llvm::outs() << "Version: " << MARCO_VERSION << "\n";
#endif

    return true;
  }

  // Honor -mmlir. The options must be registered and parsed before the MLIR
  // context and the pass managers are created.
  if (const auto &mlirArgs = ci->getFrontendOptions().mlirArgs;
      !mlirArgs.empty()) {
    mlir::registerMLIRContextCLOptions();
    mlir::registerPassManagerCLOptions();
    mlir::registerAsmPrinterCLOptions();

    llvm::SmallVector<const char *> args;
    args.push_back("marco (MLIR option parsing)");

    for (const std::string &arg : mlirArgs) {
      args.push_back(arg.c_str());
    }

    if (!llvm::cl::ParseCommandLineOptions(args.size(), args.data(), "",
                                           &llvm::errs())) {
      return false;
    }
  }

  // If there were errors in processing arguments, don't do anything else.
  if (ci->getDiagnostics().hasErrorOccurred()) {
    return false;
  }

  // Create and execute the frontend action.
  std::unique_ptr<FrontendAction> act(createFrontendAction(*ci));

  if (!act) {
    return false;
  }

  return ci->executeAction(*act);
}
} // namespace marco::frontend
