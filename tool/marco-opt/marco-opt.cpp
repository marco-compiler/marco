#include "marco/Codegen/Conversion/Passes.h"
#include "marco/Codegen/Lowering/BaseModelica/Bridge.h"
#include "marco/Dialect/BaseModelica/IR/Dialect.h"
#include "marco/Dialect/BaseModelica/Transforms/AllInterfaces.h"
#include "marco/Dialect/BaseModelica/Transforms/Passes.h"
#include "marco/Dialect/IDA/IR/Dialect.h"
#include "marco/Dialect/KINSOL/IR/Dialect.h"
#include "marco/Dialect/Modelica/Transforms/Passes.h"
#include "marco/Dialect/Runtime/IR/Dialect.h"
#include "marco/Dialect/Runtime/Transforms/AllInterfaces.h"
#include "marco/Dialect/Runtime/Transforms/Passes.h"
#include "marco/Dialect/SUNDIALS/IR/Dialect.h"
#include "marco/Dialect/FMI3/IR/Dialect.h"
#include "marco/Dialect/FMI3/Transforms/Passes.h"
#include "marco/Dialect/FMI3/Transforms/AllInterfaces.h"
#include "marco/Frontend/Passes.h"
#include "mlir/InitAllDialects.h"
#include "mlir/InitAllExtensions.h"
#include "mlir/InitAllPasses.h"
#include "mlir/Target/LLVMIR/Dialect/Builtin/BuiltinToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Dialect/LLVMIR/LLVMToLLVMIRTranslation.h"
#include "mlir/Tools/mlir-opt/MlirOptMain.h"

int main(int argc, char *argv[]) {
  // Register the dialects.
  mlir::DialectRegistry registry;

  mlir::registerAllDialects(registry);

  registry.insert<mlir::ida::IDADialect>();
  registry.insert<mlir::kinsol::KINSOLDialect>();
  registry.insert<mlir::bmodelica::BaseModelicaDialect>();
  registry.insert<mlir::modeling::ModelingDialect>();
  registry.insert<mlir::runtime::RuntimeDialect>();
  registry.insert<mlir::sundials::SUNDIALSDialect>();
  registry.insert<mlir::fmi3::FMI3Dialect>();

  // Register the extensions.
  mlir::registerAllExtensions(registry);

  // Register the external models.
  mlir::bmodelica::registerAllDialectInterfaceImplementations(registry);
  mlir::runtime::registerAllDialectInterfaceImplementations(registry);

  // Register the passes defined by MARCO.
  marco::codegen::registerConversionPasses();

  mlir::bmodelica::registerBaseModelicaPasses();
  mlir::modelica::registerModelicaPasses();
  mlir::runtime::registerRuntimePasses();
  mlir::fmi3::registerFMI3Passes();
  marco::frontend::registerFrontendPasses();

  // Register MLIR built-in transformations.
  mlir::registerAllPasses();

  // Register the dialect translations.
  mlir::registerBuiltinDialectTranslation(registry);
  mlir::registerLLVMDialectTranslation(registry);

  return mlir::asMainReturnCode(
      mlir::MlirOptMain(argc, argv, "MARCO optimizer driver\n", registry));
}
